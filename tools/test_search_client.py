import socket
import json

if __name__ == "__main__":
    try:
        s = socket.socket()
        s.connect(("127.0.0.1", 18080))
        s.sendall(b'{"cmd":"ping"}\n')
        data = s.recv(4096)
        print("Response:", data.decode("utf-8"))
        s.close()
    except Exception as e:
        print("Error connecting to search server:", e)
