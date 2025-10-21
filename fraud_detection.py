from flask import Flask, render_template, request, jsonify
import os
import sys
import json
import traceback
import glob
import joblib
import pandas as pd

app = Flask(__name__, static_folder='static', template_folder='templates')

# Safe model load so the app still runs and can return JSON errors instead of crashing with HTML
model = None
try:
    model = joblib.load('model.pkl')
except Exception as e:
    print("Model load failed:", e, file=sys.stderr)
    traceback.print_exc(file=sys.stderr)
    model = None

# Load optional metrics.json (kept for other summary numbers)
metrics = {}
metrics_path = os.path.join(os.path.dirname(__file__), 'metrics.json')
if os.path.exists(metrics_path):
    try:
        with open(metrics_path, 'r', encoding='utf-8') as fh:
            metrics = json.load(fh) or {}
    except Exception:
        print("Failed to load metrics.json", file=sys.stderr)
        metrics = {}

def _compute_fraud_by_type_from_csv(model, metrics):
    """
    Compute fraud counts per transaction type using model.pkl predictions.
    - Reads online-payments.csv (or any CSV in data/)
    - Normalizes type values (strip + upper)
    - Tries direct model prediction, falls back to one-hot encoding + feature alignment
    - Ensures keys: CASH_OUT, PAYMENT, CASH_IN, TRANSFER, DEBIT (zero if missing)
    """
    import glob, sys, traceback

    KNOWN_TYPES = ['CASH_OUT', 'PAYMENT', 'CASH_IN', 'TRANSFER', 'DEBIT']

    if model is None:
        return metrics

    # find dataset
    csv_candidates = [
        os.path.join(os.path.dirname(__file__), 'online-payments.csv'),
        os.path.join(os.path.dirname(__file__), 'data', 'online-payments.csv'),
        os.path.join(os.path.dirname(__file__), 'data', 'transactions.csv'),
        os.path.join(os.path.dirname(__file__), 'data', 'sample_transactions.csv'),
    ]
    csv_candidates += glob.glob(os.path.join(os.path.dirname(__file__), 'data', '*.csv'))
    found = next((p for p in csv_candidates if os.path.exists(p)), None)
    if not found:
        return metrics

    try:
        # read full file (so distribution matches notebook)
        df = pd.read_csv(found, low_memory=False)
        cols_lower = {c.lower(): c for c in df.columns}
        if 'type' not in cols_lower:
            return metrics
        type_col = cols_lower['type']

        # normalized type series
        type_series = df[type_col].astype(str).str.strip().str.upper().fillna('UNKNOWN')

        # build minimal features for prediction
        mapping_candidates = {
            'amount': ['amount'],
            'oldbalanceOrg': ['oldbalanceorg', 'old_balance_org', 'oldbalance_org'],
            'newbalanceOrig': ['newbalanceorig', 'new_balance_orig', 'newbalance_orig'],
            'oldbalanceDest': ['oldbalancedest', 'old_balance_dest', 'oldbalance_dest'],
            'newbalanceDest': ['newbalancedest', 'new_balance_dest', 'newbalance_dest'],
            'step': ['step']
        }
        sample = pd.DataFrame(index=df.index)
        sample['type'] = type_series
        for out_col, cands in mapping_candidates.items():
            found_col = None
            for cand in cands:
                if cand in cols_lower:
                    found_col = cols_lower[cand]
                    break
            if found_col:
                sample[out_col] = pd.to_numeric(df[found_col], errors='coerce').fillna(0)
            else:
                sample[out_col] = 0

        # Try predicting directly (works if saved model is a pipeline that handles preprocessing)
        preds = None
        try:
            if hasattr(model, 'predict_proba'):
                probs = model.predict_proba(sample)[:, 1]
                preds = (probs >= 0.5).astype(int)
            else:
                preds = model.predict(sample).astype(int)
        except Exception:
            # Fallback: one-hot encode type and align to model.feature_names_in_ if available
            sample2 = pd.get_dummies(sample, columns=['type'], prefix='', prefix_sep='')
            feature_names = getattr(model, 'feature_names_in_', None)
            if feature_names is not None:
                # ensure all expected feature columns exist
                for col in feature_names:
                    if col not in sample2.columns:
                        sample2[col] = 0
                sample2 = sample2[list(feature_names)]
            try:
                if hasattr(model, 'predict_proba'):
                    probs = model.predict_proba(sample2)[:, 1]
                    preds = (probs >= 0.5).astype(int)
                else:
                    preds = model.predict(sample2).astype(int)
            except Exception:
                preds = None

        # Count predicted frauds by normalized type
        counts = {t: 0 for t in KNOWN_TYPES}
        if preds is not None:
            for t_val, p in zip(type_series, preds):
                if int(p) == 1:
                    k = str(t_val).upper()
                    if k in counts:
                        counts[k] += 1
                    else:
                        counts.setdefault(k, 0)
                        counts[k] += 1

        # ensure all known types present
        for t in KNOWN_TYPES:
            counts.setdefault(t, 0)

        # update metrics with uppercase keys
        metrics['fraud_by_type'] = counts
        return metrics

    except Exception:
        print("Failed to compute fraud_by_type from CSV", found, file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return metrics

# call after metrics load
metrics = _compute_fraud_by_type_from_csv(model, metrics or {})

@app.route('/')
def home():
    # Build a small summary about the loaded model for the template
    model_info = {
        'model_loaded': model is not None,
        'model_type': type(model).__name__ if model is not None else None,
        'has_predict_proba': hasattr(model, 'predict_proba') if model is not None else False,
        'classes_': getattr(model, 'classes_', None),
        'feature_names_in_': getattr(model, 'feature_names_in_', None)
    }
    return render_template('index.html', model_info=model_info, metrics=(metrics or {}))

@app.route('/analyze', methods=['GET', 'POST'])
@app.route('/analyze/', methods=['GET', 'POST'])
def analyze():
    print(f"DEBUG: /analyze called — method={request.method} path={request.path}", file=sys.stderr)
    if request.method == 'GET':
        return jsonify({'error': 'This endpoint accepts POST with form data. Submit via the form or POST to /analyze.'}), 200

    try:
        # Basic server-side validation
        ALLOWED_TYPES = {'PAYMENT', 'TRANSFER', 'CASH_IN', 'CASH_OUT', 'DEBIT'}
        transaction_type = request.form.get('transaction_type', '').strip()
        if transaction_type not in ALLOWED_TYPES:
            return jsonify({'error': f'Invalid transaction_type. Allowed: {sorted(list(ALLOWED_TYPES))}'}), 400

        def parse_positive_float(key):
            v = request.form.get(key)
            if v is None:
                raise ValueError(f"Missing field: {key}")
            try:
                # disallow letters by ensuring conversion from stripped string and non-negative
                fv = float(v)
            except Exception:
                raise ValueError(f"Field {key} must be numeric")
            if fv < 0:
                raise ValueError(f"Field {key} must be >= 0")
            return fv

        amount = parse_positive_float('amount')
        if amount > 9_000_000:
            return jsonify({'error': 'Amount exceeds maximum allowed (9,000,000)'}), 400

        origin_old = parse_positive_float('origin_old')
        origin_new = parse_positive_float('origin_new')
        dest_old = parse_positive_float('dest_old')
        dest_new = parse_positive_float('dest_new')
        step = parse_positive_float('step')

        if model is None:
            return jsonify({'error': 'Model not loaded. Check server logs for details.'}), 500

        # Prepare data for prediction
        data = pd.DataFrame({
            'type': [transaction_type],
            'amount': [amount],
            'oldbalanceOrg': [origin_old],
            'newbalanceOrig': [origin_new],
            'oldbalanceDest': [dest_old],
            'newbalanceDest': [dest_new],
            'step': [step]
        })

        # One-hot encode type if necessary
        data = pd.get_dummies(data)

        # Align with model expected features if available
        feature_names = getattr(model, 'feature_names_in_', None)
        if feature_names is not None:
            for col in feature_names:
                if col not in data.columns:
                    data[col] = 0
            data = data[list(feature_names)]
        # else: leave data as-is and hope model pipeline handles it

        # Get probability if available
        adjusted = False
        if hasattr(model, 'predict_proba'):
            prob = float(model.predict_proba(data)[0][1])
        else:
            # fallback: use predict (0/1) -> map to 0.0 or 1.0
            pred = int(model.predict(data)[0])
            prob = float(pred)

        # Heuristic tweak to increase sensitivity on extreme transactions (transparent and conservative)
        # If amount is very large and origin balance dropped a lot, bump probability a bit.
        try:
            if amount >= 100_000 and origin_old > 0 and origin_new < origin_old * 0.5:
                prob = min(0.999, prob + 0.15)  # add 15% chance (cap at ~99.9%)
                adjusted = True
        except Exception:
            pass

        prediction = 1 if prob >= 0.5 else 0
        probability_pct = f"{prob * 100:.2f}%"
        result_text = "⚠️ Fraud Detected!" if prediction == 1 else "✅ Transaction is Safe"

        return jsonify({
            'result': result_text,
            'probability': probability_pct,
            'adjusted': adjusted,
            'details': {
                'Transaction Type': transaction_type,
                'Amount': amount,
                'Origin Old Balance': origin_old,
                'Origin New Balance': origin_new,
                'Destination Old Balance': dest_old,
                'Destination New Balance': dest_new,
                'Step': step
            }
        })

    except ValueError as ve:
        return jsonify({'error': str(ve)}), 400
    except Exception as e:
        # include traceback only in logs; return concise JSON to client
        print("Analyze error:", e, file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return jsonify({'error': 'Internal server error'}), 500

@app.route('/_model_debug', methods=['GET'])
def model_debug():
    """
    Returns simple diagnostics about the loaded model and runs one sample prediction.
    Use query params to override sample values, e.g.:
    /_model_debug?transaction_type=TRANSFER&amount=90000&origin_old=100000&origin_new=10000&dest_old=5000&dest_new=95000&step=300
    """
    sample = {
        'transaction_type': request.args.get('transaction_type', 'TRANSFER'),
        'amount': request.args.get('amount', '90000'),
        'origin_old': request.args.get('origin_old', '100000'),
        'origin_new': request.args.get('origin_new', '10000'),
        'dest_old': request.args.get('dest_old', '5000'),
        'dest_new': request.args.get('dest_new', '95000'),
        'step': request.args.get('step', '300')
    }

    info = {
        'model_loaded': model is not None,
        'model_type': type(model).__name__ if model is not None else None,
        'has_predict_proba': hasattr(model, 'predict_proba') if model is not None else None,
        'classes_': getattr(model, 'classes_', None) if model is not None else None,
        'feature_names_in_': getattr(model, 'feature_names_in_', None) if model is not None else None
    }

    if model is None:
        return jsonify({'info': info, 'sample': sample}), 200

    try:
        # Build DataFrame same way analyze() does
        df = pd.DataFrame({
            'type': [sample['transaction_type']],
            'amount': [float(sample['amount'])],
            'oldbalanceOrg': [float(sample['origin_old'])],
            'newbalanceOrig': [float(sample['origin_new'])],
            'oldbalanceDest': [float(sample['dest_old'])],
            'newbalanceDest': [float(sample['dest_new'])],
            'step': [float(sample['step'])]
        })
        df = pd.get_dummies(df)

        # align with feature_names_in_ if available
        feature_names = getattr(model, 'feature_names_in_', None)
        if feature_names is not None:
            for c in feature_names:
                if c not in df.columns:
                    df[c] = 0
            df = df[list(feature_names)]

        # run prediction / probability
        result = {}
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(df)[0].tolist()
            # include shape and vector
            result['predict_proba'] = proba
            # try to map class -> positive prob index
            result['classes_'] = getattr(model, 'classes_', None)
        else:
            pred = model.predict(df)[0]
            result['predict'] = int(pred)

        info['sample_input_columns'] = df.columns.tolist()
        return jsonify({'info': info, 'sample': sample, 'result': result}), 200
    except Exception as ex:
        return jsonify({'info': info, 'sample': sample, 'error': str(ex)}), 500

@app.route('/_fraud_by_type', methods=['GET'])
def fraud_by_type_debug():
    """
    Compute fraud_by_type from available CSV/model and return it.
    Use ?force=1 to recompute ignoring metrics.json.
    """
    force = request.args.get('force') == '1'
    # If force is true, compute from scratch; otherwise prefer existing metrics
    computed = _compute_fraud_by_type_from_csv(model, {} if force else (metrics or {}))

    return jsonify({
        'metrics_has_fraud_by_type': bool(metrics.get('fraud_by_type')),
        'metrics_value': metrics.get('fraud_by_type'),
        'computed': computed.get('fraud_by_type', {})
    }), 200

@app.errorhandler(Exception)
def handle_exception(e):
    # Return JSON instead of HTML for any unhandled exceptions (useful when debugging)
    return jsonify({
        'error': str(e),
        'trace': traceback.format_exc()
    }), 500

if __name__ == '__main__':
    app.run(debug=True)
