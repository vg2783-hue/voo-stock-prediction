import numpy as np
import pandas as pd


def load_voo_data(data_dir="data"):
    """Load VOO prices, build our indicators, and merge in the Treasury bond rates."""

    # The best people create their own data
    VOO = pd.read_csv(f"{data_dir}/VOO.csv")

    # 15 day and 200 day simple moving averages
    VOO['15-SMA'] = VOO["Close"].rolling(window=15).mean()
    VOO['200-SMA'] = VOO["Close"].rolling(window=200).mean()

    # Daily percent change
    VOO['Change'] = VOO["Close"].pct_change(periods=1)

    # Split the change into gains and losses
    VOO['Loss'] = np.where(VOO['Change'] < 0, VOO['Change'], 0)
    VOO['Gain'] = np.where(VOO['Change'] > 0, VOO['Change'], 0)

    # 14 day average gain and loss
    VOO['AV Gain'] = VOO['Gain'].rolling(window=14).mean()
    VOO['AV Loss'] = VOO['Loss'].rolling(window=14).mean().abs()

    # RS and RSI
    VOO['RS'] = VOO['AV Gain'] / VOO['AV Loss']
    VOO['RSI'] = 100 - (100 / (1 + VOO['RS']))

    # Bond rates (merge on date so the time frames line up)
    Bond_Rates_2026 = pd.read_csv(f"{data_dir}/2026 Bond Rates.csv")
    Bond_Rates_2025 = pd.read_csv(f"{data_dir}/2025 Bond Rates.csv")
    Bond_Rates_2024 = pd.read_csv(f"{data_dir}/2024 Bond Rates.csv")
    Bond_Rates_From_2023_2020 = pd.read_csv(f"{data_dir}/Bond Rates From 2020-2023.csv")
    # this file uses lowercase names ('date', '5 yr'), so make them match the others ('Date', '5 Yr')
    Bond_Rates_From_2023_2020.columns = Bond_Rates_From_2023_2020.columns.str.title()

    for df in [Bond_Rates_2026, Bond_Rates_2025, Bond_Rates_2024, Bond_Rates_From_2023_2020]:
        df['Dates'] = pd.to_datetime(df['Date'])
    Combined = pd.concat([Bond_Rates_2026, Bond_Rates_2025, Bond_Rates_2024,
                          Bond_Rates_From_2023_2020]).sort_values(by='Dates', ascending=True)
    Combined = Combined.drop(columns='Date')

    VOO['Dates'] = pd.to_datetime(VOO['Date'])
    VOO = VOO.sort_values(by='Dates', ascending=True)
    New_df = VOO.merge(Combined, on='Dates').reset_index(drop=True)
    return New_df
