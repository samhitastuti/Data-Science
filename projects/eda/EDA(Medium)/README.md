
# Online Shoppers Purchasing Intention - EDA

## 1. Project Overview

The objective of this project is to analyse online shopping session behaviour and identify characteristics associated with successful purchases.

The analysis compares purchasing and non-purchasing sessions using exploratory data analysis, statistical hypothesis testing and effect-size measurements.

## 2. Dataset

Dataset: Online Shoppers Purchasing Intention Dataset

Source: UCI Machine Learning Repository

https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset

- Total records: 12,330
- Total features: 17
- Target variable: Revenue
- Target type: Binary (True/False)

## 3. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- SciPy

## 4. Data Preprocessing

The dataset was inspected for:

- Missing values
- Duplicate records
- Data types
- Numerical and categorical distributions
- Revenue class balance

The following variables were treated as categorical:

- OperatingSystems
- Browser
- Region
- TrafficType
- Month
- VisitorType
- Weekend

Revenue was converted into a Boolean target variable.

## 5. Skewness Analysis

The three duration variables were highly right-skewed.

| Feature | Raw Skew | Log1p Skew |
|---|---:|---:|
| Administrative_Duration | 5.616 | 0.255 |
| Informational_Duration | 7.579 | 1.919 |
| ProductRelated_Duration | 7.263 | -1.421 |

Log1p transformation reduced skewness in all three features.

Administrative_Duration became approximately symmetric, while the other two features retained some skewness.

## 6. Correlation Analysis

Pearson correlation was used to identify highly correlated numerical feature pairs.

| Feature 1 | Feature 2 | Correlation |
|---|---|---:|
| BounceRates | ExitRates | 0.913 |
| ProductRelated | ProductRelated_Duration | 0.861 |

BounceRates and ExitRates showed strong redundancy.

ExitRates was retained as the representative feature in a reduced feature set, while both variables were preserved in the original dataset for analysis.

ProductRelated and ProductRelated_Duration were retained because they represent different aspects of engagement: page count and time spent.

Integer-coded categorical variables were excluded from meaningful numerical correlation interpretation.

## 7. Categorical Analysis

The Chi-square test of independence was applied to VisitorType, Weekend and Month.

Cramér's V was used to measure association strength.

| Feature | P-value | Cramér's V |
|---|---:|---:|
| VisitorType | 4.27e-30 | 0.105 |
| Weekend | 0.00127 | 0.029 |
| Month | 2.24e-77 | 0.177 |

### Findings

- VisitorType has a weak association with purchasing.
- Weekend has a statistically significant but very weak association.
- Month has the strongest categorical association among the three tested features.
- New visitors have a higher conversion rate than returning visitors.

Conversion rates:

- New visitors: 24.9%
- Returning visitors: 13.9%
- Other: 18.8%

## 8. Numerical Analysis

The Mann-Whitney U test was used because numerical features were skewed and contained many zero values.

Rank-biserial correlation was used to measure effect size.

| Feature | Buyer Median | Non-buyer Median | Rank-Biserial |
|---|---:|---:|---:|
| Administrative | 2.00 | 0.00 | 0.254 |
| Administrative_Duration | 52.37 | 0.00 | 0.247 |
| Informational | 0.00 | 0.00 | 0.130 |
| Informational_Duration | 0.00 | 0.00 | 0.124 |
| ProductRelated | 29.00 | 16.00 | 0.317 |
| ProductRelated_Duration | 1109.91 | 510.19 | 0.346 |
| BounceRates | 0.000 | 0.0043 | -0.227 |
| ExitRates | 0.016 | 0.0286 | -0.406 |
| PageValues | 16.76 | 0.00 | 0.727 |
| SpecialDay | 0.00 | 0.00 | -0.073 |

### Findings

- PageValues has the strongest association with purchasing.
- ExitRates has a strong negative association.
- Product-related page visits and duration have moderate positive associations.
- SpecialDay has a very small practical effect despite statistical significance.
- Informational features have relatively small effects.

## 9. Answers to Research Questions

### Which feature has a tiny p-value but almost no practical effect?

Weekend has a p-value of 0.00127 but a Cramér's V of only 0.029. SpecialDay also has a very small p-value but a weak rank-biserial correlation of -0.073.

### PageValues separates buyers well. Would you know it before purchase happens?

Not necessarily. PageValues may incorporate information influenced by the purchase process. Its availability must be checked before using it in a pre-purchase prediction model to avoid target leakage.

### Do new or returning visitors convert better, and what could explain it?

New visitors have a higher observed conversion rate of approximately 24.9%, compared with 13.9% for returning visitors.

Returning visitors may browse repeatedly before purchasing, whereas some new visitors may arrive with stronger immediate purchase intent.

These results show association, not causation.

## 10. Final Conclusion

The analysis shows that online purchasing behaviour is associated with visitor engagement, product-page activity, exit rates, visitor type and month.

ProductRelated_Duration and ProductRelated show meaningful positive relationships with Revenue, while ExitRates shows a strong negative relationship.

PageValues is the strongest numerical separator, but its potential target leakage makes it unsuitable for an assumed pre-purchase prediction task without further investigation.

The project demonstrates why statistical significance and practical effect size must be considered together when interpreting data.
