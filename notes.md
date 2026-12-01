
Problems:
- cohort A >> cohort B
- many missing values for gene, time_since_intake_on, time_since_intake_off, on, off
  - fill `gene` randomly based on mean occurence (partitioned by cohort)?
  - try looking if close records could be grouped (for instance 30971 and 30972 that have just 4 months difference)
  - split before and after ledd: one is expected to have no `on` before it
  - model `age_at_diagnosis` from progression of `off`
- does not seem like there is any strong outliers, only some high values for on and off, but no single outliers but rather continous

Next steps:
- One hot encode categorical variables
- strategys for imputing missing data
- Predict score as a function of time
- Split datasets, regularize

For Gaia dumbass: hugher motor score = you move less