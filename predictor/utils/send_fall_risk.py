import socket

ip = "192.168.89.76"
port = 9999

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

try:
    while True:
        message = input("Enter the value to send (or 'exit' to quit): ")

        if message.lower() == "exit":
            print("Exiting...")
            break

        sock.sendto(message.encode(), (ip, port))
except Exception as e:
    print(f"Error sending message: {e}")
finally:
    sock.close()
