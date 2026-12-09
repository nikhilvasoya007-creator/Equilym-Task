import argparse
import json
from pathlib import Path
import math
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent

def predict(values):
    if not isinstance(values, list) or len(values) != 30:
        raise ValueError('Exactly 30 ordered numerical values are required.')
    numbers = []
    for i, value in enumerate(values):
        if value is None or isinstance(value, bool):
            raise ValueError(f'Feature {i + 1} must be a numerical value, not missing or boolean.')
        try:
            number = float(value)
        except (ValueError, TypeError, OverflowError):
            raise ValueError(f'Feature {i + 1} is not numeric.') from None
        if not math.isfinite(number):
            raise ValueError(f'Feature {i + 1} must be finite (no missing values, NaN or infinity).')
        numbers.append(number)
    model = joblib.load(ROOT / 'model.joblib')
    row = pd.DataFrame([numbers], columns=model.feature_names_in_)
    label = int(model.predict(row)[0])
    probs = model.predict_proba(row)[0]
    names = {0: 'malignant', 1: 'benign'}
    return {'class': label, 'label': names[label],
            'probabilities': {names[int(c)]: float(p) for c, p in zip(model.classes_, probs)}}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Educational breast cancer classifier')
    parser.add_argument('values', nargs='*', help='30 numerical values in dataset feature order')
    parser.add_argument('--input', type=Path, help='JSON file containing an array of 30 values')
    args = parser.parse_args()
    try:
        if args.input is not None and args.values:
            raise ValueError('Provide either --input or positional values, not both.')
        values = json.loads(args.input.read_text()) if args.input is not None else args.values
        print(json.dumps(predict(values), indent=2))
    except (ValueError, OSError) as error:
        parser.exit(2, f'Error: {error}\n')
