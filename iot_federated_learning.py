import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
import IPython.display as display

# Define normal range thresholds for biomarkers
normal_ranges = {
    'LH': (5, 20),  # IU/L
    'FSH': (4.7, 21.5),  # IU/L
    'Testosterone': (6, 86),  # ng/dL
    'Insulin': (2.6, 24.9),  # µU/mL
    'CycleRegularity': (21, 35),  # days
    'OvarianSize': (3, 5),  # cm
    'FolliclesCount': (0, 12),  # number of follicles
    'EndometrialThickness': (7, 14),  # mm
    'Cysts': (0, 10)  # number of cysts
}

# Function to determine PCOS risk based on biomarker values exceeding normal ranges
def check_abnormal_levels(row):
    risk_factors = []
    
    if row['LH'] > normal_ranges['LH'][1]:
        risk_factors.append('High LH')
    if row['FSH'] < normal_ranges['FSH'][0]:
        risk_factors.append('Low FSH')
    if row['Testosterone'] > normal_ranges['Testosterone'][1]:
        risk_factors.append('High Testosterone')
    if row['Insulin'] > normal_ranges['Insulin'][1]:
        risk_factors.append('High Insulin')
    if row['CycleRegularity'] < normal_ranges['CycleRegularity'][0] or row['CycleRegularity'] > normal_ranges['CycleRegularity'][1]:
        risk_factors.append('Irregular Cycle')
    if row['OvarianSize'] > normal_ranges['OvarianSize'][1]:
        risk_factors.append('Large Ovaries')
    if row['FolliclesCount'] > normal_ranges['FolliclesCount'][1]:
        risk_factors.append('High Follicle Count')
    if row['EndometrialThickness'] > normal_ranges['EndometrialThickness'][1]:
        risk_factors.append('Thick Endometrium')
    if row['Cysts'] > normal_ranges['Cysts'][1]:
        risk_factors.append('High Cysts Count')
    
    return risk_factors

# Load the dataset (assuming the dataset is uploaded as 'pcos_data.csv')
data = pd.read_csv('/content/pcos_data_with_ucg.csv')

# Select relevant features for clustering and risk prediction (including UCG-related features)
features = ['BMI', 'Testosterone', 'Insulin', 'CycleRegularity', 'OvarianSize', 'FolliclesCount', 'EndometrialThickness', 'Cysts', 'LH', 'FSH']

# Standardizing the selected features for clustering
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data[features])

# Apply KMeans clustering to classify into 3 risk levels: Low, Moderate, High
kmeans = KMeans(n_clusters=3, random_state=42)  # 3 clusters representing 3 risk levels
data['RiskLevel'] = kmeans.fit_predict(scaled_data)

# Check abnormal levels and add risk factors
data['RiskFactors'] = data.apply(check_abnormal_levels, axis=1)

# Define advice based on risk level and identified risk factors
def get_advice(row):
    risk_factors = row['RiskFactors']
    if row['RiskLevel'] == 0:  # Low Risk
        return "Low Risk: Maintain a healthy lifestyle. Annual check-ups recommended."
    elif row['RiskLevel'] == 1:  # Moderate Risk
        advice = "Moderate Risk: Consider lifestyle modifications and monitoring. Tablets may be prescribed based on individual conditions."
        if len(risk_factors) > 0:
            advice += " Risk factors: " + ", ".join(risk_factors) + "."
        return advice
    elif row['RiskLevel'] == 2:  # High Risk
        advice = "High Risk: Immediate intervention may be required. Tablets or medical treatment might be prescribed. If condition worsens, invasive treatments might be necessary."
        if len(risk_factors) > 0:
            advice += " Risk factors: " + ", ".join(risk_factors) + "."
        return advice
    else:
        return "No Risk: Continue regular monitoring."

data['Advice'] = data.apply(get_advice, axis=1)

# Create a DataFrame for personalized risk levels and advice
advice_df = data[['Age', 'BMI', 'LH', 'FSH', 'Testosterone', 'Insulin', 'EndometrialThickness', 'RiskLevel', 'Advice']].copy()

# Optionally, you can map risk levels to labels for clarity
risk_level_mapping = {0: 'Low Risk', 1: 'Moderate Risk', 2: 'High Risk'}
advice_df['RiskLevel'] = advice_df['RiskLevel'].map(risk_level_mapping)

# Display the advice in tabular format
display.display(advice_df)

# For AMWR and FL, we need to prepare the dataset for regression tasks
X = data[features].values
y = data['RiskLevel'].values  # Treating risk level as target for AMWR

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Adaptive Moving Window Regression (AMWR) Simulation ---
# Sliding window model to adapt to recent data
window_size = 10  # Size of the window (recent data used to update the model)
amwr_predictions = []

for i in range(len(X_test)):
    start_idx = max(0, i - window_size)  # Start of the window
    X_window = X_train[start_idx:i+1]  # Recent window of data
    y_window = y_train[start_idx:i+1]
    
    # Train the model on the current window
    model = Ridge(alpha=1.0)
    model.fit(X_window, y_window)
    prediction = model.predict(X_test[i].reshape(1, -1))
    amwr_predictions.append(prediction)

# --- Federated Learning Simulation ---
# Simulating federated learning across multiple clients (subsets of the data)
class FederatedLearning:
    def __init__(self, num_clients=3, window_size=10):
        self.num_clients = num_clients
        self.window_size = window_size
        self.models = []

    def train_on_clients(self, X_train, y_train):
        for client_id in range(self.num_clients):
            client_data_X = X_train[client_id::self.num_clients]  # Distribute data across clients
            client_data_y = y_train[client_id::self.num_clients]
            
            # Simulate client-side training using AMWR
            model = Ridge(alpha=1.0)
            model.fit(client_data_X, client_data_y)
            self.models.append(model)

    def aggregate_models(self):
        # Aggregate model coefficients and intercepts from all clients
        aggregated_model = Ridge(alpha=1.0)
        
        # Aggregate the coefficients and intercepts
        aggregated_coeffs = np.mean([model.coef_ for model in self.models], axis=0)
        aggregated_intercept = np.mean([model.intercept_ for model in self.models])
        
        # Set the aggregated coefficients and intercepts
        aggregated_model.coef_ = aggregated_coeffs
        aggregated_model.intercept_ = aggregated_intercept
        
        return aggregated_model

# Initialize Federated Learning model
fl_model = FederatedLearning(num_clients=3, window_size=10)
fl_model.train_on_clients(X_train, y_train)

# Aggregate the models after training
aggregated_model = fl_model.aggregate_models()

# Predict using the aggregated model
fl_predictions = aggregated_model.predict(X_test)

# Calculate prediction accuracy (Mean Squared Error)
amwr_mse = mean_squared_error(y_test, amwr_predictions)
fl_mse = mean_squared_error(y_test, fl_predictions)

print(f"AMWR Mean Squared Error: {amwr_mse}")
print(f"Federated Learning Mean Squared Error: {fl_mse}")

# Optionally save the results to a new CSV file
advice_df.to_csv('pcos_risk_predictions_with_UCG_AMWR_FL_and_Advice.csv', index=False)
