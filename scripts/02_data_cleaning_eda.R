library(dplyr)
library(ggplot2)

churn_raw <- read.csv("data/Customer Churn.csv")

churn <- churn_raw

# Standardise column names
names(churn) <- tolower(
  gsub("[^A-Za-z0-9]+", "_", names(churn))
)

names(churn)
dim(churn)
str(churn)

churn <- churn %>%
  mutate(
    complains = factor(
      complains,
      levels = c(0, 1),
      labels = c("No", "Yes")
    ),
    tariff_plan = factor(
      tariff_plan,
      levels = c(1, 2),
      labels = c("Pay_as_you_go", "Contractual")
    ),
    status = factor(
      status,
      levels = c(1, 2),
      labels = c("Active", "Non_active")
    ),
    age_group = factor(age_group),
    churn = factor(
      churn,
      levels = c(0, 1),
      labels = c("No", "Yes")
    )
  )

str(churn)

colSums(is.na(churn))

sum(is.na(churn))

mean(!complete.cases(churn)) * 100

sum(duplicated(churn))

churn[duplicated(churn), ]

summary(churn)

numeric_data <- churn %>%
  select(where(is.numeric))

sapply(numeric_data, min)
sapply(numeric_data, max)

sapply(numeric_data, function(x) {
  sum(x < 0, na.rm = TRUE)
})

par(mfrow = c(3, 3))

for (variable in names(numeric_data)) {
  boxplot(
    numeric_data[[variable]],
    main = variable,
    col = "lightblue"
  )
}

par(mfrow = c(1, 1))

table(churn$age, churn$age_group)

churn %>%
  distinct(age, age_group) %>%
  arrange(age)

# Run only after confirming redundancy

churn <- churn %>%
  select(-age)

set.seed(123)

predictors <- churn %>%
  select(-churn)

profile <- do.call(
  paste,
  c(predictors, sep = "|")
)

groups <- data.frame(
  profile = profile,
  churn = churn$churn
) %>%
  group_by(profile) %>%
  summarise(
    stratum = ifelse(
      n_distinct(churn) > 1,
      "Mixed",
      as.character(first(churn))
    ),
    .groups = "drop"
  )

train_groups <- groups %>%
  group_by(stratum) %>%
  slice_sample(prop = 0.8) %>%
  ungroup()

train <- churn[profile %in% train_groups$profile, ]
test <- churn[!profile %in% train_groups$profile, ]

dim(train)
dim(test)

prop.table(table(train$churn))
prop.table(table(test$churn))

table(train$churn)

prop.table(table(train$churn)) * 100

ggplot(train, aes(x = churn, fill = churn)) +
  geom_bar() +
  labs(
    title = "Distribution of Customer Churn",
    x = "Churn Status",
    y = "Number of Customers"
  ) +
  theme_minimal() +
  theme(legend.position = "none")

library(tidyr)

train %>%
  select(where(is.numeric)) %>%
  pivot_longer(
    cols = everything(),
    names_to = "variable",
    values_to = "value"
  ) %>%
  ggplot(aes(x = value)) +
  geom_histogram(
    bins = 30,
    fill = "steelblue",
    colour = "white"
  ) +
  facet_wrap(~ variable, scales = "free") +
  theme_minimal() +
  labs(
    title = "Distribution of Numerical Predictors",
    x = NULL,
    y = "Frequency"
  )

train %>%
  select(churn, where(is.numeric)) %>%
  pivot_longer(
    cols = -churn,
    names_to = "variable",
    values_to = "value"
  ) %>%
  ggplot(aes(
    x = churn,
    y = value,
    fill = churn
  )) +
  geom_boxplot() +
  facet_wrap(~ variable, scales = "free_y") +
  theme_minimal() +
  theme(legend.position = "none") +
  labs(
    title = "Numerical Predictors by Churn Status",
    x = "Churn",
    y = NULL
  )

train %>%
  select(where(is.factor)) %>%
  pivot_longer(
    cols = -churn,
    names_to = "variable",
    values_to = "category",
    values_transform = list(category = as.character)
  ) %>%
  ggplot(aes(x = category, fill = churn)) +
  geom_bar(position = "fill") +
  facet_wrap(~ variable, scales = "free_x") +
  scale_y_continuous(
    labels = scales::percent
  ) +
  theme_minimal() +
  labs(
    title = "Churn Proportion by Category",
    x = NULL,
    y = "Proportion",
    fill = "Churn"
  )

install.packages("corrplot")

numeric_train <- train %>%
  select(where(is.numeric))

cor_matrix <- cor(numeric_train)

round(cor_matrix, 2)

corrplot(
  cor_matrix,
  method = "color",
  type = "upper",
  addCoef.col = "black",
  number.cex = 0.6,
  tl.col = "black",
  tl.srt = 45
)

which(
  abs(cor_matrix) > 0.8 &
    upper.tri(cor_matrix),
  arr.ind = TRUE
)

dir.create("data/processed",
           recursive = TRUE,
           showWarnings = FALSE)

saveRDS(churn, "data/processed/churn_clean.rds")

saveRDS(train, "data/processed/train.rds")

saveRDS(test, "data/processed/test.rds")
