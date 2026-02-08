import pandas as pd

URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv"


def run_example():
    """Simple runner used by tests and recruiters to quickly run the example.

    Returns the last observed passenger count (int) to indicate the script ran.
    """
    df = pd.read_csv(URL, parse_dates=["Month"])
    df.columns = ["Month", "Passengers"]
    # simple sanity: return last value
    return int(df['Passengers'].iloc[-1])


if __name__ == '__main__':
    v = run_example()
    print(f"Last observed passengers: {v}")
