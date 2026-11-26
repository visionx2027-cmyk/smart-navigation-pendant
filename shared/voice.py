import socket

LAPTOP_IP = "10.73.10.157"
LAPTOP_PORT = 5005

def speak(text):
    """Send text through SSH tunnel to laptop TTS server."""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.connect((LAPTOP_IP, LAPTOP_PORT))
        sock.sendall(text.encode("utf-8"))
        sock.close()
    except Exception as e:
        print(f"Failed to send audio text: {e}")
