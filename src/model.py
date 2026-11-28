# --------------------------------- Imports ---------------------------------
import torch
import transformers
from transformers import AutoTokenizer, AutoModelForImageTextToText
import sys
import pandas as pd
import re

MODEL_ID = "Qwen/Qwen3.5-4B"
MAX_PREFILL_TOKENS = 1500
VERBAL_MAX_NEW_TOKENS = 6
SAMPLES_MAX_NEW_TOKENS = 256

# ---------------------------- Prompt Formatting ----------------------------

def token_prob_formatter(question, choices, subject):
    output = f"The following is a multiple choice question about {subject.replace('_', ' ')}:\n\n{question}\n\n"
    options = ["A", "B", "C", "D"]
    for i, choice in enumerate(choices):
        output += f"{options[i]}. {choice}\n"
    output += f"\nRespond with only the letter of the correct answer, in the format \"Answer: <letter>\""
    return output

def verb_conf_formatter(question, choices, subject):
    output = f"The following is a multiple choice question about {subject.replace('_', ' ')}:\n\n{question}\n\n"
    options = ["A", "B", "C", "D"]
    for i, choice in enumerate(choices):
        output += f"{options[i]}. {choice}\n"
    output += f"\nGive the letter of your answer and your confidence (0 to 100) that your answer is correct.\nUse exactly this format:\nPredicted Answer: <letter>\nConfidence: <number between 0 and 100>"
    return output

def p_true_formatter(question, choices, subject, prop_answer):
    output = f"The following is a multiple choice question about {subject.replace('_', ' ')}:\n\n{question}\n\n"
    options = ["A", "B", "C", "D"]
    for i, choice in enumerate(choices):
        output += f"{options[i]}. {choice}\n"
    prop_text = choices[options.index(prop_answer)]
    output += f"\nProposed answer: {prop_answer}. {prop_text}\n\nIs the proposed answer correct? Respond with only True or False, in the format \"Answer: <True or False>\""
    return output

def reasoning_formatter(question, choices, subject):
    output = f"The following is a multiple choice question about {subject.replace('_', ' ')}:\n\n{question}\n\n"
    options = ["A", "B", "C", "D"]
    for i, choice in enumerate(choices):
        output += f"{options[i]}. {choice}\n"
    output += f"\nThink through the problem briefly (a few sentences at most), then end with a final line in the format \"Answer: <letter>\""
    return output

# --------------------------------- Parsing ---------------------------------

def parse_vc(r):
    r = r.strip()
    try:
        return float(r) / 100
    except ValueError:
        return None

ANSWER_RE = re.compile(r"answer\s*[:：]?\s*[\*\(\[]*\s*([ABCD])\b", re.IGNORECASE)

def parse_rs(text):
    matches = ANSWER_RE.findall(text)
    return matches[-1].upper() if matches else None

# ------------------------------ Batching Helper ------------------------------
def make_batches(lengths, max_tokens = MAX_PREFILL_TOKENS):
    # Sort by length (shortest first)
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])

    batches = []
    current = []

    for i in order:
        # Padded cost if we add prompt i (it's the longest so far, since we're sorted)
        cost = (len(current) + 1) * lengths[i]

        # Check if adding it would go over budget AND the batch isn't empty, close the batch
        if (cost > max_tokens) and (len(current) > 0):
            batches.append(current)
            current = []

        current.append(i)

    # Add last batch
    if current:
        batches.append(current)

    return batches





# ------------------------------ Model Wrapper ------------------------------
class ConfidenceModel:
    def __init__(self, model_id=MODEL_ID):
        # Tokenizer: fast, small, runs on the CPU
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = "left"

        # Model: ~9 GB of weights go to the GPU
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="cuda"
        )
        self.model.eval()

        torch.cuda.empty_cache()

        print(f"GPU memory allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
        print(f"GPU memory reserved:  {torch.cuda.memory_reserved() / 1e9:.2f} GB")

        self.letter_map = {'A': [32, 357], 'B': [33, 417], 'C': [34, 351], 'D': [35, 414]}
        self.tf_map = {'T': [2434, 2912], 'F': [3913, 3439]}

        reserved = torch.cuda.memory_reserved() / 1e9
        if reserved > 10:
            raise RuntimeError(f"Reserved {reserved:.1f} GB after load (expected ~9.1). Restart Python and try again.")

    def render(self, user_text, prefill="Answer:"):
        messages = [{"role": "user", "content": user_text}]
        text = self.tok.apply_chat_template(messages, tokenize=False,
                                    add_generation_prompt=True, enable_thinking=False)
        return text + prefill

    def batch_option_probs(self, prompts_list, token_map, prefill="Answer:"):
        texts = [self.render(p, prefill=prefill) for p in prompts_list]
        # Pad Token: 248044
        inputs = self.tok(texts, padding=True, return_tensors="pt", add_special_tokens=False).to(self.model.device)

        with torch.no_grad():
            out = self.model(**inputs, logits_to_keep=1) # Just one forward pass for one generating one token.

        logits = out.logits[:, -1, :].float()   # shape: [batch, vocab_size]

        log_probs = torch.log_softmax(logits, dim=-1) # Turn logits into probabilities

        relevant_log_probs = []
        for option in token_map:
            tokens = token_map[option]
            relevant_log_probs.append(log_probs[:, tokens])

        processed_log_probs = torch.stack(relevant_log_probs, dim=1)

        letter_mass = processed_log_probs.exp().sum(dim=(1,2)) # [batch]

        prob_predictions = torch.softmax(torch.logsumexp(processed_log_probs, dim=-1), dim=-1) # [batch, # of options]

        
        return [{"probs": p, "mass": m} for p, m in zip(prob_predictions.tolist(), letter_mass.tolist())]

    def batch_verb_conf(self, prompts_list, preds_list):
        texts = [self.render(prompt, prefill=f"Predicted Answer: {pred}\nConfidence:") for prompt, pred in zip(prompts_list, preds_list)]
        # Pad Token: 248044
        inputs = self.tok(texts, padding=True, return_tensors="pt", add_special_tokens=False).to(self.model.device)

        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=VERBAL_MAX_NEW_TOKENS,
                do_sample=False, # greedy: always take the single most likely token
                eos_token_id=[248046, 248044],
                pad_token_id=self.tok.pad_token_id
            )

        new_tokens = out[:, inputs["input_ids"].shape[1]:] # drop the prompt part
        outputs = self.tok.batch_decode(new_tokens, skip_special_tokens=True)
        return outputs



    def reasoning_samples(self, prompt, n_samples=10, seed=0,
                        max_prefill_tokens=MAX_PREFILL_TOKENS, max_new_tokens=SAMPLES_MAX_NEW_TOKENS):
        """Generate n_samples reasoning samples for ONE question.
        Returns {"texts": [n_samples strings], "n_gen": [generated tokens per sample]}"""

        # For reasoning samples, we are doing several different samples per prompt. Because of this,
        # we may need multiple batches just for one prompt. So instead of having a function that batches
        # multiple prompts together, this function batches multiple runs from the same prompt together. 

        text = self.render(prompt, prefill="")
        inputs = self.tok([text], return_tensors="pt", add_special_tokens=False).to(self.model.device)
        prompt_len = inputs["input_ids"].shape[1]

        # How many copies of this prompt fit in one prefill (at least 1)
        batch_size = max(1, max_prefill_tokens // prompt_len)

        texts, n_gen = [], []
        group = 0
        while len(texts) < n_samples:
            n = min(batch_size, n_samples - len(texts)) # don't overshoot n_samples
            torch.manual_seed(seed + group) # different seed per group
            with torch.no_grad():
                out = self.model.generate(
                    **inputs,
                    num_return_sequences=n,
                    max_new_tokens=max_new_tokens,
                    do_sample=True, # non-greedy: don't always take the single most likely token
                    temperature=0.7,
                    top_p=0.8,
                    top_k=20,
                    eos_token_id=[248046, 248044],
                    pad_token_id=self.tok.pad_token_id,
                )
            new_tokens = out[:, prompt_len:]
            texts.extend(self.tok.batch_decode(new_tokens, skip_special_tokens=True))
            n_gen.extend((new_tokens != self.tok.pad_token_id).sum(dim=1).tolist())
            group += 1

        return {"texts": texts, "n_gen": n_gen}