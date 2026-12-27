import os
import sys
from contextlib import contextmanager

import chatGPT

#### CONTROL PANEL
min_age = 5
max_age = 100


if os.name == "nt": # windows OS
	import msvcrt

	@contextmanager
	def quiet_terminal():
		try:
			yield
		finally:
			while msvcrt.kbhit():   # discard keys typed while waiting
				msvcrt.getwch()
else: # any real OS
	import termios

	@contextmanager
	def quiet_terminal():
		if not sys.stdin.isatty():
			yield
			return
		fd = sys.stdin.fileno()
		old = termios.tcgetattr(fd)
		new = termios.tcgetattr(fd)
		new[3] &= ~termios.ECHO               # lflags: echo off
		termios.tcsetattr(fd, termios.TCSADRAIN, new)
		try:
			yield
		finally:
			termios.tcflush(fd, termios.TCIFLUSH)   # drop typed-ahead input
			termios.tcsetattr(fd, termios.TCSADRAIN, old)


def ask(msg: str) -> str:
	print("LUCE sta pensando...", end="", flush=True)
	try:
		with quiet_terminal():
			return chatGPT.chat(msg)
	finally:
		print("\r\033[K", end="")   # carriage return + erase line


def init():
	age = 0
	while True:
		ans = input("Quanti anni hai? ")
		try:
			age = int(ans)
		except ValueError:
			print("Errore: comando non riconosciuto")
			continue
		if age < min_age or age > max_age:
			print("Errore: numero non valido")
		else:
			break
	chatGPT.init(age)
	print("Sistema: scrivi \"esci\" per uscire\n\nLUCE:", chatGPT.welcome_message)


def main():
	init()

	while True:
		try:
			out_msg = input("Tu: ")
			if out_msg.strip().lower() == "esci":
				break
			in_msg = ask(out_msg)
			print("LUCE: " + in_msg)
		except KeyboardInterrupt:
			break

	print("Arrivederci!")

if __name__ == "__main__":
	main()
