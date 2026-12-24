import json

RESPONSE_FILE = "out/responses.jsonl"

def load_responses_to_fix():
	response_list = []
	with open(RESPONSE_FILE, "r", encoding="utf-8") as f:
		for line in f:
			response = json.loads(line)
			text = response["response"]
			if not ("</think>" in text):
				continue
			_, text = text.split("</think>", 1)
			response["response"] = text.strip()
			response["model_name"] += "--thinking-stripped"
			response_list.append(response)
	return response_list


def main():
	response_list = load_responses_to_fix()
	with open(RESPONSE_FILE, "a", encoding="utf-8") as file:
		for response in response_list:
			line = json.dumps(response, ensure_ascii=False)
			line += "\n"
			file.write(line)
	print("done.")
main()
