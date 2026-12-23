import json
import numpy as np

EVALUATION_FILE = "out/evaluations.jsonl"
AVERAGE_FILE = "out/averages.json"

def load_evaluations():
	evaluation_list = []
	with open(EVALUATION_FILE, "r", encoding="utf-8") as f:
		for line in f:
			data = json.loads(line)
			if not data["parse_ok"]:
				continue
			del data["judge_model"]
			del data["parse_ok"]
			del data["explanation"]
			del data["truncated_response"]
			del data["generation_time"]
			del data["raw_output"]
			evaluation_list.append(data)
	print("-"*20, len(evaluation_list))
	return evaluation_list

def make_empty_analysis():
	return {
		"prompt_id_list": [],
		"accuracy_list": [],
		"instruction_following_list": [],
		"clarity_list": [],
		"overall_list": [],
		"n_language_ok": 0,
	}

def extract_data(evaluation_list):
	data = {}
	for evaluation in evaluation_list:
		model_name = evaluation["model_name"]
		if not (model_name in data):
			data[model_name] = make_empty_analysis()
		analysis = data[model_name]
		if evaluation["prompt_id"] in analysis["prompt_id_list"]:
			continue
		for key in ["prompt_id", "accuracy", "instruction_following", "clarity", "overall"]:
			analysis[key + "_list"].append(evaluation[key])
		if evaluation["language_ok"]:
			analysis["n_language_ok"] += 1
	return data

def compute_average(data):
	average_list = {}
	for model_name, analysis in data.items():
		CMA = {} # current model average
		for key in ["accuracy", "instruction_following", "clarity", "overall"]:
			CMA[key] = {
				"mu": np.mean(analysis[key + "_list"]),
				"sigma": np.std(analysis[key + "_list"])
			}
		CMA["size"] = len(analysis["accuracy_list"])
		CMA["n_language_ok"] = analysis["n_language_ok"]
		average_list[model_name] = CMA
	return average_list

def store_average(average):
	with open(AVERAGE_FILE, "w", encoding="utf-8") as file:
		json.dump(average, file, indent="\t", ensure_ascii=False)

def main():
	evaluation_list = load_evaluations()
	per_model_data_lists = extract_data(evaluation_list)
	per_model_averages = compute_average(per_model_data_lists)
	store_average(per_model_averages)
	print(json.dumps(per_model_averages, indent="\t", ensure_ascii=False))
	print("done.")

if __name__ == "__main__":
	main()
