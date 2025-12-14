# CPS843_Tennis_Match_Detector

## Requirements

Python 3.12

## Installation

```
python3.12 -m venv venv
```

```
source ./venv/bin/activate
```

```
pip install -r requirements.txt
```

### Download required models

[Fine Tuned Tennis Court Model](https://drive.google.com/file/d/107F8wEAQa3jhzDKADDmqMry00mLfQ2rt/view?usp=sharing)

[Fine Tunes Tennis Ball Model](https://drive.google.com/file/d/107F8wEAQa3jhzDKADDmqMry00mLfQ2rt/view?usp=sharing)

Once downloaded, place the weights into the "models folder"

### Optional: Convert Models into OpenVINO format

Users using Intel hardware can experience significant performance improvements by converting model weights to OpenVINO format before running

```
python ./models/ConvertModels.py
```

In order to use OpenVINO format, ensure to switch the target model paths in `main.py`

## Usage

Execute the program

```
python3 ./main.py
```

Annotated videos and CSV data will be exported to the `output/` folder
