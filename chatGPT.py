#import os
from openai import OpenAI

client = None
previous_response_id = None
instruction_message = None
welcome_message = None


#BASE_URL = "https://mockgpt.wiremockapi.cloud/v1"
BASE_URL = "http://127.0.0.1:5000/v1"
API_KEY = "sk-fake-api"
MODEL = "gpt-4o-mini"
INSTRUCTION_MESSAGE_PATH = "instruction_message.txt"
WELCOME_MESSAGE_PATH = "welcome_message.txt"


def init(age : int):
	global instruction_message, welcome_message
	with open(INSTRUCTION_MESSAGE_PATH, "r", encoding="utf-8") as fp:
		instruction_message = fp.read().format(age=age)
	with open(WELCOME_MESSAGE_PATH, "r", encoding="utf-8") as fp:
		welcome_message = fp.read().format(age=age).replace("\n", "")
	setConnection()


def new_chat():
	global previous_response_id
	previous_response_id = None


def setConnection():
	global client
	client = OpenAI(
		api_key=API_KEY,
		base_url=BASE_URL
	)
	new_chat()


def chat(input_msg : str, model: str = MODEL, web_search : bool = False, file_search : bool = False) -> str:
	global previous_response_id

	if any(x is None for x in (client, instruction_message, welcome_message)):
		raise RuntimeError("Module is not initialized. Call init() first.")

	# prompt
	prompt = []
	if previous_response_id == None:
		prompt.extend([
			{
				"role": "developer",
				"content": instruction_message
			},
			{
				"role": "assistant",
				"content": welcome_message
			}
		])
	prompt.append({
		"role": "user",
		"content": input_msg
	})

	# tools
	tools = []
	if web_search:
		tools.append({"type": "web_search"})
	if file_search:
		tools.append({
			"type": "file_search",
			"vector_store_ids": ["vs_..."]
		})

	# parameters (using kwargs)
	kwargs = {
		"model": model,
		"input": prompt
	}
	if previous_response_id != None:
		kwargs["previous_response_id"] = previous_response_id
	if tools:
		kwargs["tools"] = tools
		kwargs["tool_choice"] = "auto"

	# send, update, return
	response = client.responses.create(**kwargs)
	previous_response_id = response.id

	#print(response)
	return response.output_text
