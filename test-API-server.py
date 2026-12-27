import json
import time

with open("mock-response.json") as fp:
	risposta = json.load(fp)

risposta["output"][0]["content"][0]["text"] = "Test di risposta LUCE"
from flask import Flask, jsonify, request

app = Flask(__name__)

@app.post("/v1/responses")
def responses():
	# validation
	auth_header = request.headers.get("Authorization")
	if not auth_header:
		return {"error": "Missing Authorization header"}, 401
	data = request.get_json(silent=True)
	if not data:
		return jsonify(error="missing data"), 400
	if not "model" in data:
		return jsonify(error="missing model"), 400
	if not "input" in data:
		return jsonify(error="missing input"), 400
	prompt_list = data["input"]
	if not prompt_list:
		return jsonify(error="missing input"), 400
	for prompt in prompt_list:
		if not "role" in prompt:
			return jsonify(error="missing role"), 400
		if not "content" in prompt:
			return jsonify(error="missing content"), 400
	# /validation

	#return jsonify(status="ok")
	#print(risposta)
	time.sleep(2)
	return risposta

@app.errorhandler(404)
def not_found(e):
	return jsonify(error="not found"), 404


if __name__ == "__main__":
	app.run(host="0.0.0.0", port=5000, debug=True)
