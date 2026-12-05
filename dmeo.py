import pandas as pd
import numpy as np
from pathlib import Path

FILE = Path(__file__).parent / "Cold_Chain_All_13_Scenarios_Dataset.xlsx"

# ==========================================
# 1. Load datasets
# ==========================================

def load_data():
    logistics = pd.read_excel(
        FILE, sheet_name="S1 Logistics Telemetry"
    )

    carrier = pd.read_excel(
        FILE, sheet_name="S2 Carrier Telemetry"
    )

    return logistics, carrier


# ==========================================
# 2. Synchronize timestamps
# ==========================================

def preprocess(logistics, carrier):

    # Logistics timestamps are already in IST
    logistics["timestamp"] = pd.to_datetime(
        logistics["Timestamp_IST"]
    )

    logistics["arrival_time"] = pd.to_datetime(
        logistics["Recorded_At_IST"]
    )

    # Convert carrier timestamps from UTC to IST
    carrier["timestamp"] = pd.to_datetime(
        carrier["Observed_UTC"]
    ) + pd.Timedelta(hours=5, minutes=30)

    carrier["arrival_time"] = pd.to_datetime(
        carrier["Recorded_UTC"]
    ) + pd.Timedelta(hours=5, minutes=30)

    logistics = logistics.sort_values(
        ["Shipment_ID", "timestamp", "arrival_time"]
    )

    carrier = carrier.sort_values(
        ["Carrier_Ref", "timestamp", "arrival_time"]
    )

    return logistics, carrier


# ==========================================
# 3. Match shipment IDs with carrier IDs
# ==========================================

def match_shipments(logistics, carrier):

    # Dataset-specific mapping:
    # SH1001 -> CR5001
    # SH1002 -> CR5002

    logistics["Carrier_Ref"] = (
        logistics["Shipment_ID"]
        .str.replace("SH", "", regex=False)
        .astype(int)
        .add(4000)
        .astype(str)
        .radd("CR")
    )

    return logistics, carrier


# ==========================================
# 4. Feature engineering
# ==========================================

def generate_features(logistics, carrier):

    rows = []

    for shipment_id, group in logistics.groupby("Shipment_ID"):

        group = group.sort_values("timestamp")

        carrier_ref = group["Carrier_Ref"].iloc[0]
        vehicle_id = group["Vehicle_ID"].iloc[0]

        carrier_group = carrier[
            (carrier["Carrier_Ref"] == carrier_ref) &
            (carrier["Vehicle_Ref"] == vehicle_id)
        ]

        min_temp = group["Min_C"].iloc[0]
        max_temp = group["Max_C"].iloc[0]

        timestamps = pd.date_range(
            start=group["timestamp"].min(),
            end=group["timestamp"].max(),
            freq="10min"
        )

        for t in timestamps:

            # Only use readings available at prediction time
            history = group[
                (group["timestamp"] <= t) &
                (group["arrival_time"] <= t)
            ].sort_values(["timestamp", "arrival_time"])

            history = history.drop_duplicates(
                subset="timestamp", keep="last"
            )

            carrier_history = carrier_group[
                (carrier_group["timestamp"] <= t) &
                (carrier_group["arrival_time"] <= t)
            ].sort_values(["timestamp", "arrival_time"])

            carrier_history = carrier_history.drop_duplicates(
                subset="timestamp", keep="last"
            )

            # Initialize feature values
            delta_t = np.nan
            delta_c = np.nan
            sensor_gap = np.nan
            safe_room = np.nan
            door_count = np.nan
            ambient_temp = np.nan
            compressor = np.nan
            current_temp = np.nan
            upper_room = np.nan
            lower_room = np.nan
            reading_age = np.nan

            missing_data = 1
            carrier_missing = 1
            excursion = np.nan

            if not carrier_history.empty:
                carrier_age = (
                    t - carrier_history.iloc[-1]["timestamp"]
                ).total_seconds() / 60

                carrier_missing = int(carrier_age >= 10)

            if not history.empty:

                current = history.iloc[-1]

                current_temp = current["Temp_C"]
                compressor = current["Compressor_Util_Pct"]

                reading_age = (
                    t - current["timestamp"]
                ).total_seconds() / 60

                missing_data = int(reading_age >= 10)

                # ----------------------------------
                # Feature 1: Temperature change
                # Feature 2: Compressor change
                # ----------------------------------

                if len(history) >= 2:

                    previous = history.iloc[-2]

                    elapsed = (
                        current["timestamp"] -
                        previous["timestamp"]
                    ).total_seconds() / 60

                    if elapsed == 10:

                        delta_t = (
                            current["Temp_C"] -
                            previous["Temp_C"]
                        )

                        delta_c = (
                            current["Compressor_Util_Pct"] -
                            previous["Compressor_Util_Pct"]
                        )

                # ----------------------------------
                # Feature 3: Sensor gap
                # ----------------------------------

                matching = carrier_history[
                    carrier_history["timestamp"] ==
                    current["timestamp"]
                ]

                if not matching.empty:

                    carrier_temp = matching.iloc[-1]["Temp_C"]

                    sensor_gap = abs(
                        current_temp - carrier_temp
                    )

                # ----------------------------------
                # Feature 4: Safe room
                # ----------------------------------

                upper_room = max_temp - current_temp
                lower_room = current_temp - min_temp

                safe_room = min(upper_room, lower_room)

                # ----------------------------------
                # Feature 5: Door activity
                # ----------------------------------

                recent = history[
                    history["timestamp"] >
                    t - pd.Timedelta(minutes=30)
                ]

                # Require all three expected readings
                if len(recent) == 3:
                    door_count = recent["Door_Open"].sum()

                # ----------------------------------
                # Feature 6: Outside temperature
                # ----------------------------------

                ambient_temp = current["Ambient_C"]

                # Current excursion check
                excursion = int(
                    current_temp > max_temp or
                    current_temp < min_temp
                )

            rows.append({
                "shipment_id": shipment_id,
                "carrier_ref": carrier_ref,
                "vehicle_id": vehicle_id,
                "timestamp": t,

                # Six primary features
                "delta_t": delta_t,
                "delta_c": delta_c,
                "sensor_gap": sensor_gap,
                "safe_room": safe_room,
                "door_count": door_count,
                "ambient_temp": ambient_temp,

                # Additional safety features
                "current_temp": current_temp,
                "compressor_util": compressor,
                "upper_room": upper_room,
                "lower_room": lower_room,
                "reading_age_min": reading_age,
                "missing_data": missing_data,
                "carrier_missing": carrier_missing,
                "current_excursion": excursion
            })

    return pd.DataFrame(rows)


# ==========================================
# 5. Main function
# ==========================================

def main():

    logistics, carrier = load_data()

    print("Logistics records:", len(logistics))
    print("Carrier records:", len(carrier))

    logistics, carrier = preprocess(logistics, carrier)

    logistics, carrier = match_shipments(logistics, carrier)

    features = generate_features(logistics, carrier)

    output = FILE.parent / "features.csv"
    features.to_csv(output, index=False)

    print("\nFeature engineering completed!")
    print("Total feature rows:", len(features))
    print("Total shipments:", features["shipment_id"].nunique())

    print("\nFirst 10 rows:")
    print(features.head(10).to_string(index=False))

    print("\nMissing values:")
    print(features.isna().sum())

    print("\nFeature statistics:")
    print(features.describe())

    print("\nOutput saved:", output)


if __name__ == "__main__":
    main()