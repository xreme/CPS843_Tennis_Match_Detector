import csv
import os

class CsvWriter():
    def __init__(self, output_filename):
       self.output_filename = output_filename
       print(f"CSV Writer initialized for file: {os.path.abspath(self.output_filename)}")

    def write_data(self, fieldnames, data):
        try:
            with open(self.output_filename, 'w', newline='') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
                if data is not None:
                    writer.writerows(data)
        except IOError:
            print(f"Error: Could not write to file {self.output_filename}")

    def append_data(self, data):
        try:
            with open(self.output_filename, 'a', newline='') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerows(data)
        except IOError:
            print(f"Error: Could not write to file {self.output_filename}")