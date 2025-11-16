# src/utils.py
from scipy.stats import skew, kurtosis, shapiro
def check_distribution(df, column_name ):
  """
  ตรวจสอบ Kurtosis, Skewness และ Normality ของคอลัมน์ใน DataFrame

  Args:
    df: pandas DataFrame.

  Returns:
    พิมพ์ค่า Kurtosis, Skewness และผลการทดสอบ Shapiro-Wilk 
  """

  #column_name = input("กรุณาใส่ชื่อคอลัมน์ที่ต้องการตรวจสอบ: ")

  if column_name not in df.columns:
    print(f"Error: ไม่พบคอลัมน์ '{column_name}' ใน DataFrame")
    return

  data = df[column_name]

  # คำนวณ Kurtosis 
  kurtosis_value = kurtosis(data)

  # คำนวณ Skewness
  skewness_value = skew(data)

  # ทดสอบ Normality ด้วย Shapiro-Wilk test
  stat, p = shapiro(data)

  print(f"Column: {column_name}")
  print(f"Kurtosis: {kurtosis_value:.4f}")
  print(f"Skewness: {skewness_value:.4f}")
  print(f"Shapiro-Wilk Test: statistic={stat:.4f}, p-value={p:.4f}")
  if p > 0.05:
    print("Probably Gaussian (Normal distribution)")
  else:
    print("Probably not Gaussian (Normal distribution)")
  print("-" * 20)
