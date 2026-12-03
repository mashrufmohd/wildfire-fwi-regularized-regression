"""Aligned scenario inference utilities."""

import pandas as pd


SCENARIOS = {
    "Low/Rainy": {
        "Temperature": 20,
        "RH": 85,
        "Ws": 12,
        "Rain": 12.0,
        "FFMC": 45.0,
        "DMC": 5.0,
        "DC": 20.0,
        "ISI": 1.0,
        "BUI": 5.0,
        "Classes": 0,
        "Region": 0,
    },
    "Moderate": {
        "Temperature": 30,
        "RH": 55,
        "Ws": 14,
        "Rain": 1.0,
        "FFMC": 75.0,
        "DMC": 25.0,
        "DC": 60.0,
        "ISI": 5.0,
        "BUI": 30.0,
        "Classes": 1,
        "Region": 1,
    },
    "High-Risk": {
        "Temperature": 38,
        "RH": 25,
        "Ws": 18,
        "Rain": 0.0,
        "FFMC": 95.0,
        "DMC": 70.0,
        "DC": 180.0,
        "ISI": 15.0,
        "BUI": 80.0,
        "Classes": 1,
        "Region": 1,
    },
}


def predict_scenarios(model, scaler, feature_columns: list[str], scenarios=None) -> pd.DataFrame:
    """Create scenarios aligned exactly to the training feature columns."""
    scenarios = SCENARIOS if scenarios is None else scenarios
    rows = []
    for name, values in scenarios.items():
        row = {column: values.get(column, 0.0) for column in feature_columns}
        rows.append({"Scenario": name, **row})

    frame = pd.DataFrame(rows).set_index("Scenario")
    frame = frame.reindex(columns=feature_columns)
    scaled = scaler.transform(frame)
    predictions = model.predict(scaled)
    return pd.DataFrame({"Scenario": frame.index, "Predicted FWI": predictions}).set_index("Scenario")
