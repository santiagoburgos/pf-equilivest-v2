import argparse
import csv
import os
import socket
import threading
import time
from datetime import datetime

import matplotlib.pyplot as plt
import serial

now = datetime.now()
timestamp = now.strftime("%y%m%d%H%M%S")
filename = f"received_data/sensor_data_{timestamp}.csv"
os.makedirs(os.path.dirname(filename), exist_ok=True)

pitch_values = []
data_count = 0
last_second_data_count = 0

fig, ax = plt.subplots()
(line,) = ax.plot(pitch_values, marker="o")
ax.set_title("Pitch en Tiempo Real")
ax.set_xlabel("Tiempo")
ax.set_ylabel("Pitch")
ax.grid(True)


def save_to_csv(data):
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

    pitch_values.append(float(pitch))
    data_count += 1


def update_plot(frame):
    line.set_ydata(pitch_values)
    line.set_xdata(range(len(pitch_values)))
    ax.relim()
    ax.autoscale_view()
    plt.draw()


def monitor_data_rate():
    global last_second_data_count, data_count
    while True:
        time.sleep(1)
        last_second_data_count = data_count
        print(f"Data received in the last second: {last_second_data_count}")
        data_count = 0


def receive_udp(port):
    UDP_IP = "0.0.0.0"
    UDP_PORT = port

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((UDP_IP, UDP_PORT))

    print("Waiting for data via UDP...")

    while True:
        data, addr = sock.recvfrom(1024)
        message = data.decode()
        # print(f"Received from {addr}: {message}")

        save_to_csv(message)


def receive_serial(com_port):
    ser = serial.Serial(com_port, 9600)
    print(f"Waiting for data via serial on {com_port}...")

    while True:
        if ser.in_waiting > 0:
            line = ser.readline().decode("utf-8").rstrip()
            print(f"Received: {line}")

            save_to_csv(line)


def main():
    parser = argparse.ArgumentParser(
        description="Receive sensor data via WiFi (UDP) or Serial port."
    )
    parser.add_argument(
        "--mode",
        choices=["wifi", "serial"],
        required=True,
        help="Mode of receiving data: wifi or serial.",
    )
    parser.add_argument("--port", type=int, help="Port number for UDP mode.")
    parser.add_argument(
        "--com", type=str, help="COM port for Serial mode (e.g., COM3, /dev/ttyUSB0)."
    )

    args = parser.parse_args()

    threading.Thread(target=monitor_data_rate, daemon=True).start()

    if args.mode == "wifi":
        if args.port is None:
            print("Error: UDP port number is required for wifi mode.")
            return
        threading.Thread(target=receive_udp, args=(args.port,), daemon=True).start()
    elif args.mode == "serial":
        if args.com is None:
            print("Error: COM port is required for serial mode.")
            return
        threading.Thread(target=receive_serial, args=(args.com,), daemon=True).start()

    input("Press any key to exit...")


if __name__ == "__main__":
    main()
