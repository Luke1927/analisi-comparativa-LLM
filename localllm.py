import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MAX_NEW_TOKENS = 1024
MODEL = "google/gemma-4-E2B-it",
#MODEL = "google/gemma-4-E4B-it",

def load_model_wrapper(model_name):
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

	model_wrapper = (model, tokenizer)
	return model_wrapper


def generate_response(input_msg, model_wrapper):
	model, tokenizer = model_wrapper # unwrap the wrapper
	# INPUT
	message = [{"role": "user", "content": input_msg}]
	inputs = tokenizer.apply_chat_template(
		message,
		add_generation_prompt=True,
		return_tensors="pt",
		return_dict=True,
	).to(model.device)

	# OUTPUT
	output = model.generate(
		**inputs,
		max_new_tokens=MAX_NEW_TOKENS,
		# do_sample=False,
		do_sample=True,
		temperature=0.7,
		top_p=0.9,
		pad_token_id=tokenizer.eos_token_id,
	)

	response = tokenizer.decode(
		output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
	)

	return response
