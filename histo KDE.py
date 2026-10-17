import numpy as np
from scipy.stats import gaussian_kde
import matplotlib.pyplot as plt
from ucimlrepo import fetch_ucirepo
  
# fetch dataset 
statlog_german_credit_data = fetch_ucirepo(id=144) 
  
# data (as pandas dataframes) 
X = statlog_german_credit_data.data.features 
y = statlog_german_credit_data.data.targets

# metadata 
# print(statlog_german_credit_data.metadata) 
  
# variable information 
print(statlog_german_credit_data.variables) 

# Age
age = X['Attribute13']
print('Min', age.min())
print('Max', age.max())
print("Size: ", len(age))
print("STD: ", np.std(age))

#################### histograms ##############
ax = plt.gca()
ax.set_xlabel('Age')

counts, bins = np.histogram(age, bins = 10)
plt.stairs(counts, bins, fill = True)
plt.show()

ax = plt.gca()
ax.set_xlabel('Age')

counts, bins = np.histogram(age, bins = 56)
plt.stairs(counts, bins, fill = True)
plt.show()

#################### KDE ##############

x_values = np.linspace(min(age), max(age), 100)
x_values_extended = np.linspace(0, max(age)+10, 100)

kde = gaussian_kde(age)	#default = Scott's
print("bandwidth using Scott's Rule: ", kde.factor) 
kde_values = kde(x_values)
kde_values_extended = kde(x_values_extended)
plt.plot(x_values_extended, kde_values_extended)
plt.fill_between(x_values, kde_values, alpha=0.5)
plt.show()

kde = gaussian_kde(age, bw_method = 'silverman')
print("bandwidth using Silverman's Rule: ", kde.factor) 
kde_values = kde(x_values)
kde_values_extended = kde(x_values_extended)
plt.plot(x_values_extended, kde_values_extended)
plt.fill_between(x_values, kde_values, alpha=0.5)
plt.show()

kde = gaussian_kde(age, bw_method=0.05)
kde_values = kde(x_values)
kde_values_extended = kde(x_values_extended)
plt.plot(x_values_extended, kde_values_extended)
plt.fill_between(x_values, kde_values, alpha=0.5)
plt.show()

