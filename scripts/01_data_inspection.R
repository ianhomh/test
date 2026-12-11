# Customer Churn Prediction
# 01 - Data Inspection

library(tidyverse)
library(janitor)

set.seed(123)

# Import the original dataset
churn_raw <- read.csv("data/Customer Churn.csv")

# Standardise column names
churn <- clean_names(churn_raw)

# Number of observations and variables
dim(churn)

# Variable names
names(churn)

# Structure of the dataset
str(churn)

# First six observations
head(churn)

# Descriptive statistics
summary(churn)

# Missing values for each variable
colSums(is.na(churn))

# Total missing values
sum(is.na(churn))

# Percentage of rows with missing values
mean(!complete.cases(churn)) * 100

# Number of identical rows
sum(duplicated(churn))

# Number of distinct values per variable
sapply(churn, n_distinct)

# Frequency of churn and non-churn
table(churn$churn)

# Percentage distribution
prop.table(table(churn$churn)) * 100

ggplot(churn, aes(x = factor(churn),
                  fill = factor(churn))) +
  geom_bar() +
  scale_x_discrete(labels = c("Non-Churn", "Churn")) +
  labs(
    title = "Distribution of Customer Churn",
    x = "Customer Status",
    y = "Number of Customers"
  ) +
  theme_minimal() +
  theme(legend.position = "none")

ggsave(
  "figures/churn_distribution.png",
  width = 7,
  height = 5,
  dpi = 300
)