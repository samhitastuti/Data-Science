import matplotlib.pyplot as plt
import numpy as np
x=np.array([10, 25, 31, 47, 52])
y=np.array([2020, 2021, 2022, 2023, 2024])

plt.plot(y,x,marker='o')
plt.grid(True)
plt.show()
plt.scatter(y,x)
plt.show()

categories = ['A', 'B', 'C', 'D', 'E']
values = [10, 20, 15, 25, 30]
plt.bar(categories, values)
plt.show()
plt.pie(values, labels=categories)
plt.show()
figure, ax = plt.subplots(2,2)
plt.show()
plt.axes[0,0].plot(y,x)
plt.axes[0,1].scatter(y,x)
plt.axes[1,0].bar(categories, values)
plt.axes[1,1].pie(values, labels=categories)