import csv
import os

class CsvWriter():
    def __init__(self, output_filename):
       self.output_filename = os.path.dirname(output_filename) 

    def write_data(self, fieldnames, data):
        try:
            with open(self.output_filename, 'w', newline='') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(data)
                
            print(f"\nSuccessfully exported data to: {os.path.abspath(self.output_filename)}")

        except IOError:
            print(f"Error: Could not write to file {self.output_filename}")

    def append_data(self, fieldnames, data):
        try:
            file_exists = os.path.isfile(self.output_filename)
            with open(self.output_filename, 'a', newline='') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                if not file_exists:
                    writer.writeheader()
                writer.writerows(data)
                
            print(f"\nSuccessfully appended data to: {os.path.abspath(self.output_filename)}")

        except IOError:
            print(f"Error: Could not write to file {self.output_filename}")