import os
import sys

from huggingface_hub import snapshot_download

from models import judge, model_list

host_type = os.getenv("HOST_TYPE", "workstation").lower()
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"


def download(model_name):
	print(f"\nScaricamento di {model_name} in corso...")
	try:
		snapshot_download(repo_id=model_name, max_workers=8)
	except Exception as e:  # noqa: BLE001
		print(f"\nErrore durante lo scaricamento di {model_name}:\n\t{e}")
	print(f"\n{'=' * 29}\n|| Scaricamento completato ||\n{'=' * 29}")


def main():
	index = None
	argc = len(sys.argv)
	if argc == 2:
		index = int(sys.argv[1])
	elif argc > 2:
		raise ValueError("Too many parameters")

	if index is None:
		for model_name in model_list:
			download(model_name)

		if host_type == "workstation" or host_type == "colab":
			download(judge)
		return

	if index >= 0:
		model_name = model_list[index]
	else:
		model_name = judge
	download(model_name)


if __name__ == "__main__":
	main()
