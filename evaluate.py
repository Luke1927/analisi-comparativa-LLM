import json
import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from models import judge

JUDGE_MAX_NEW_TOKENS = 1024

JUDGE_TEMPLATE = """You are an impartial judge. Evaluate the quality of an AI assistant's response to the user question below.

[Question]
{question}

[Assistant's response]
{response}
{extra}
Evaluate the response on these criteria:
- accuracy (1-5): is the content correct, without errors or invented facts?
- instruction_following (1-5): does it do what was asked, respecting any constraints in the question (length, format, tone)?
- clarity (1-5): is it well organized, coherent and easy to follow?
- overall (1-10): your overall judgment of the response.

Scale: 1 = very poor, 3 = acceptable, 5 = excellent (overall: 1 = very poor, 10 = excellent).

Rules:
- Be objective. Do not reward length, markdown formatting or emojis in themselves; reward substance.
- Judge only the response, not which model might have written it.
- language_ok is true only if the response is written in the same language as the question.

Reply with ONLY a JSON object, with no text before or after it, in exactly this format:
{{"explanation": "<at most 3 sentences>", "accuracy": <1-5>, "instruction_following": <1-5>, "clarity": <1-5>, "overall": <1-10>, "language_ok": <true or false>}}"""
# double brackets for escaping .format()


PROMPT_FILE = "dataset/prompts.json"
RESPONSE_FILE = "out/responses.jsonl"
EVALUATION_FILE = "out/evaluations.jsonl"

def load_prompts():
	with open(PROMPT_FILE, "r", encoding="utf-8") as f:
		prompt_list = json.load(f)
		return {p["id"]: p for p in prompt_list}

def load_responses():
	response_list = []
	with open(RESPONSE_FILE, "r", encoding="utf-8") as f:
		for line in f:
			response_list.append(json.loads(line))
	return {p["id"]: p for p in response_list}

def load_completed_prompts():
	pass


def load_model(model_name):
	print(f"Caricamento di {model_name}...")
	quant_config = BitsAndBytesConfig(
		load_in_4bit=True,
		bnb_4bit_compute_dtype=torch.float16,
		bnb_4bit_quant_type="nf4",
	)
	tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
	model = AutoModelForCausalLM.from_pretrained(
		model_name,
		quantization_config=quant_config,
		device_map="auto",
		local_files_only=True,
	)

	print("Modello caricato. Device del modello:", model.device)
	device_map = getattr(model, "hf_device_map", None)
	if device_map:
		print("Device map (multi-device):", device_map)
	else:
		print("Modello interamente su un singolo device:", model.device)

	return model, tokenizer


def generate_response(model, tokenizer, prompt_text):
	# INPUT
	message = [{"role": "user", "content": prompt_text}]
	inputs = tokenizer.apply_chat_template(
		message,
		add_generation_prompt=True,
		return_tensors="pt",
		return_dict=True,
		enable_thinking=False,
	).to(model.device)

	# OUTPUT
	start = time.time()
	output = model.generate(
		**inputs,
		max_new_tokens=JUDGE_MAX_NEW_TOKENS,
		do_sample=False,
		# do_sample=True,
		# temperature=0.7,
		# top_p=0.9,
		pad_token_id=tokenizer.eos_token_id,
	)
	torch.cuda.synchronize()
	end = time.time()
	generation_time = round(end - start, 2)

	response = tokenizer.decode(
		output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
	)

	return response, generation_time

def parse_judgment(text):
	json_text = re.search(r"\{.*\}", text, re.DOTALL)
	if not json_text:
		return None
	try:
		json_text = json_text.group(0)
		data = json.loads(json_text)
		parsed_data = {
			"accuracy": int(data["accuracy"]),
			"instruction_following": int(data["instruction_following"]),
			"clarity": int(data["clarity"]),
			"overall": int(data["overall"]),
			"language_ok": bool(data["language_ok"]),
		}
	except Exception:  # noqa: BLE001
		return None
	for key in ["accuracy", "instruction_following", "clarity"]:
		value = parsed_data[key]
		if value < 1 or value > 5:
			return None
	value = parsed_data["overall"]
	if value < 1 or value > 10:
		return None

	explanation = ""
	if "explanation" in parsed_data:
		explanation = parsed_data["explanation"].strip()

	parsed_data["explanation"] = explanation
	return parsed_data

def generate_judgment(model, tokenizer, prompt_text):
	response, generation_time = generate_response(model, tokenizer, prompt_text)
	parsed_data = parse_judgment(response)
	if parsed_data is None:
		return None
	parsed_data["generation_time"] = generation_time
	return parsed_data

def prepare_judge_prompt(question, response, extra):
	text = JUDGE_TEMPLATE.format(question = question, response = response, extra = extra)
	return text

def store_evaluation(evaluation):
	line = json.dumps(evaluation)
	with open(RESPONSE_FILE, "a", encoding="utf-8") as file:
		file.write(line)

def main():
	judge_model, judge_tokenizer = load_model(judge)
	response_list = load_responses()
	prompt_dic = load_prompts()
	for response in response_list:
		prompt_id = response["prompt_id"]
		prompt = prompt_dic[prompt_id]
		judge_prompt_text = prepare_judge_prompt(prompt["prompt"], response["response"], "extra")
		evaluation = generate_judgment(judge_model, judge_tokenizer, judge_prompt_text)
		if evaluation is None:
			print(f"Evaluation failed for model: {response["model_name"]} prompt_id: {prompt_id}")
			continue
		store_evaluation(evaluation)
	print("done.")
