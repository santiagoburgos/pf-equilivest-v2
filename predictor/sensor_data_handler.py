"""
This module handles the reception of sensor data through UDP, serial communication, or from a CSV file,
saves the data to a CSV file, and provides methods to retrieve the data values for further processing.

The module provides the following functions:
- `save_to_csv(data)`: Saves sensor data to a CSV file.
- `simulate_data_reception(csv_file)`: Reads sensor data from a CSV file and saves it to another CSV file.
- `receive_udp(port)`: Receives sensor data over UDP and saves it to a CSV file.
- `receive_serial(com_port)`: Receives sensor data via a serial port and saves it to a CSV file.
"""

import csv
import os
import socket
import time
import traceback
from datetime import datetime

import serial


class SensorDataHandler:
    """
    Handles the reception of sensor data through UDP, serial communication, or from a CSV file,
    saves the data to a CSV file, and provides methods to retrieve the data values.

    Attributes:
        filename (str): Path to the CSV file where sensor data will be saved.
        fieldnames (list): List of field names for the CSV file.
        data_callback (function): Callback function to be called with new sensor data.

    Methods:
        __init__(): Initializes the SensorDataHandler with default settings.
        save_to_csv(data): Saves sensor data to a CSV file.
        simulate_data_reception(csv_file): Reads sensor data from a CSV file and saves it to another CSV file.
        receive_udp(port): Receives sensor data over UDP and saves it to a CSV file.
        receive_serial(com_port): Receives sensor data via a serial port and saves it to a CSV file.
    """

    def __init__(self):
        """
        Initializes the SensorDataHandler with default settings, creating a new CSV file
        to save incoming sensor data, and setting up an empty list for data values.
        """
        now = datetime.now()
        timestamp = now.strftime("%y%m%d%H%M%S")
        self.filename = f"received_data/sensor_data_{timestamp}.csv"
        os.makedirs(os.path.dirname(self.filename), exist_ok=True)

        self.fieldnames = ["pitch", "roll", "yaw", "gyrox", "gyroy", "gyroz"]

        # To simulate the data reception:
        self.csv_file = None
        self.csv_reader = None

    def save_to_csv(self, data: dict):
        """
        Saves sensor data to a CSV file.

        Args:
            data (dict): A dictionary containing sensor data with keys corresponding to sensor field names.
        """
        with open(self.filename, "a", newline="") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=data.keys())

            if csvfile.tell() == 0:
                writer.writeheader()

            writer.writerow(data)

    def simulate_data_reception(self, csv_file):
        """
        Reads sensor data from a CSV file one line at a time each time this function is called.

        Args:
            csv_file (str): The path to the CSV file containing the sensor data.

        Returns:
            dict: A dictionary containing the sensor data from the current line.
        """
        if self.csv_file is None:
            try:
                print(f"Opening CSV file: {csv_file}")
                self.csv_file = open(csv_file, "r")
                self.csv_reader = csv.DictReader(self.csv_file)
            except Exception as e:
                print(f"An error occurred while opening the CSV file: {e}")
                traceback.print_exc()
                return None

        try:
            row = next(self.csv_reader, None)
            if row:
                # print(f"Read line: {row}")
                data = {key: value for key, value in row.items()}
                # time.sleep(0.1)

                return data
            else:
                print("End of file reached.")
                self.csv_file.close()
                self.csv_file = None
                self.csv_reader = None
                return None
        except Exception as e:
            print(f"An error occurred while reading the CSV file: {e}")
            traceback.print_exc()
            return None

    def receive_udp(self, port):
        """
        Receives sensor data over UDP and saves it to a CSV file.
        Reads data only once and returns the data received.

        Args:
            port (int): The UDP port number to listen on.

        Returns:
            dict: A dictionary containing the sensor data.
        """
        udp_ip = "0.0.0.0"
        udp_port = port

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind((udp_ip, udp_port))

        print("Waiting for data via UDP...")

        message, addr = sock.recvfrom(1024)
        line = message.decode()
        print(f"Received from {addr}: {line}")

        data = dict(zip(self.fieldnames, line.split("\t")))
        self.save_to_csv(data)

        return data

    def receive_serial(self, com_port):
        """
        Receives sensor data via a serial port, saves it to a CSV file,
        and returns the data received. Reads data only once.

        Args:
            com_port (str): The COM port to use for serial communication (e.g., 'COM3', '/dev/ttyUSB0').

        Returns:
            dict: A dictionary containing the sensor data.
        """
        ser = serial.Serial(com_port, 9600)
        print(f"Waiting for data via serial on {com_port}...")

        line = ser.readline().decode("utf-8").rstrip()
        print(f"Received: {line}")

        data = dict(zip(self.fieldnames, line.split("\t")))

        self.save_to_csv(data)

        return data
