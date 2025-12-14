import csv

def extract_rally_segments(input_csv_path, output_csv_path):
    segments = []
    current_rally_start = None
    is_currently_in_rally = False

    with open(input_csv_path, mode='r', newline='') as infile:
        reader = csv.DictReader(infile)
        
        for row in reader:
            # Standardize boolean check from the CSV string
            is_rally_now = row['is_rally'].strip().lower() == 'true'
            timestamp = row['timestamp']

            if is_rally_now and not is_currently_in_rally:
                current_rally_start = timestamp
                is_currently_in_rally = True

            elif not is_rally_now and is_currently_in_rally:
                segments.append({
                    'rally_start': current_rally_start,
                    'rally_end': timestamp
                })
                is_currently_in_rally = False
                current_rally_start = None

        if is_currently_in_rally:
            segments.append({
                'rally_start': current_rally_start,
                'rally_end': timestamp
            })

    # Save the segments to a new summary CSV
    with open(output_csv_path, mode='w', newline='') as outfile:
        fieldnames = ['rally_start', 'rally_end']
        writer = csv.DictWriter(outfile, fieldnames=fieldnames)
        
        writer.writeheader()
        writer.writerows(segments)

    print(f"Rally segments successfully saved to {output_csv_path}")
    print(f"Total rallies detected: {len(segments)}")
