# Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr

# Load the dataset
df = pd.read_csv("C:\\Users\\HP\\Downloads\\Bank+Customer+Churn\\Bank_Churn.csv")
print("Dataset loaded successfully!\n")

# Show basic information
print(df.info())
print("\n")
print(df.describe())

# Check for missing values
print("\nMissing values:\n", df.isnull().sum())

# Objective 1: Customer Churn Overview
# Bar chart
sns.countplot(x='Exited', data=df, color='brown')
plt.title('Customer Churn Distribution')
plt.xlabel('Exited (0=Stayed, 1=Churned)')
plt.show()

# Pie chart
churn_counts = df['Exited'].value_counts()
plt.pie(churn_counts, labels=['Stayed', 'Churned'], autopct='%1.1f%%', colors=['orange','#66b3ff'])
plt.title('Churn Percentage')
plt.show()

# Objective 2: Demographic Impact
# Gender vs Churn
sns.countplot(x='Gender', hue='Exited', data=df, palette='pastel')
plt.title('Churn by Gender')
plt.legend(title='Exited', labels=['Stayed', 'Churned'])
plt.show()

# Geography vs Churn
sns.countplot(x='Geography', hue='Exited', data=df, palette='muted')
plt.title('Churn by Geography')
plt.legend(title='Exited', labels=['Stayed', 'Churned'])
plt.show()

# Age vs Churn
sns.histplot(data=df, x='Age', hue='Exited', bins=20, kde=True)
plt.title('Age Distribution by Churn')
plt.show()

# Objective 3: Customer Behavior
# Tenure
sns.boxplot(x='Exited', y='Tenure', data=df)
plt.title('Tenure vs Churn')
plt.xlabel('Exited (0=Stayed, 1=Churned)')
plt.show()

# Products
sns.countplot(x='NumOfProducts', hue='Exited', data=df, palette='deep')
plt.title('Products vs Churn')
plt.legend(title='Exited', labels=['Stayed', 'Churned'])
plt.show()

# Active Member
sns.countplot(x='IsActiveMember', hue='Exited', data=df, palette='coolwarm')
plt.title('Active Member vs Churn')
plt.legend(title='Exited', labels=['Stayed', 'Churned'])
plt.show()

# Objective 4: Financial Factors
# Credit Score
sns.boxplot(x='Exited', y='CreditScore', data=df)
plt.title('Credit Score vs Churn')
plt.xlabel('Exited (0=Stayed, 1=Churned)')
plt.show()

# Balance
sns.boxplot(x='Exited', y='Balance', data=df)
plt.title('Balance vs Churn')
plt.xlabel('Exited (0=Stayed, 1=Churned)')
plt.show()

# Estimated Salary
sns.boxplot(x='Exited', y='EstimatedSalary', data=df)
plt.title('Salary vs Churn')
plt.xlabel('Exited (0=Stayed, 1=Churned)')
plt.show()

# Correlation Heatmap
corr = df[['CreditScore', 'Age', 'Tenure', 'Balance', 'EstimatedSalary', 'Exited']].corr()
sns.heatmap(corr, annot=True, cmap='YlGnBu', fmt='.2f')
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

# Pearson correlation
corr_val, p_value = pearsonr(df['CreditScore'], df['Exited'])
print(f"\nCorrelation between Credit Score and Churn: {corr_val:.2f}")
print(f"P-value: {p_value:.4f}")

print("\n✓ Analysis complete! All visualizations displayed.")