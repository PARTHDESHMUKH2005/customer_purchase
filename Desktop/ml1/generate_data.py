import numpy as np
import pandas as pd

def generate_customer_data(
    n_samples=200,
    random_state=1
):
    """
    Generates synthetic customer behavior data for
    purchase prediction using logistic regression.
    """

    np.random.seed(random_state)

    # Customer behavior features
    time_on_site = np.random.uniform(1, 15, n_samples)        # minutes
    pages_viewed = np.random.randint(1, 20, n_samples)
    previous_purchases = np.random.randint(0, 5, n_samples)

    # Linear combination to simulate purchase likelihood
    score = (
        0.5 * time_on_site +
        0.3 * pages_viewed +
        1 * previous_purchases +
        np.random.normal(0, 1, n_samples)
    )

    # Convert score to binary outcome
    purchase = (score > 8).astype(int)

    df = pd.DataFrame({
        "Time_on_Site": time_on_site,
        "Pages_Viewed": pages_viewed,
        "Previous_Purchases": previous_purchases,
        "Purchase": purchase
    })

    return df


if __name__ == "__main__":
    df = generate_customer_data()
    df.to_csv("data/customer_data.csv", index=False)
    print("Synthetic customer dataset generated and saved to data/customer_data.csv")
