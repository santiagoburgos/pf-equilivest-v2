import csv
import socket


def save_to_csv(filename, data):
    global data_count
    pitch, roll, yaw, gyroy, gyrox, gyroz, index = data.split("\t")

    fieldnames = ["pitch", "roll", "yaw", "gyrox", "gyroy", "gyroz"]

    with open(filename, "a", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

        if csvfile.tell() == 0:
            writer.writeheader()

        writer.writerow(
            {
                "pitch": pitch,
                "roll": roll,
                "yaw": yaw,
                "gyrox": gyrox,
                "gyroy": gyroy,
                "gyroz": gyroz,
            }
        )


def receive_udp(filename, waiting_data_event, port=12345):
    UDP_IP = "0.0.0.0"
    UDP_PORT = port

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((UDP_IP, UDP_PORT))

    while True:
        data, addr = sock.recvfrom(1024)
        message = data.decode()
        # print("Waiting for data via UDP...", flush=True)

        save_to_csv(filename, message)
        waiting_data_event.set()
