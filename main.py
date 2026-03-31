import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import os

os.makedirs('figures2', exist_ok=True)

# Загрузка таблицы данных
df = pd.read_excel('data/FAOSTAT_data_en_3-31-2026.xls', sheet_name='Лист1')

print("\nСтолбцы:", df.columns)
df = df[['Страна', 'Производство', 'Экспорт', 'Импорт']]
df = df.dropna()
df['Производство'] = pd.to_numeric(df['Производство'])
df['Экспорт'] = pd.to_numeric(df['Экспорт'])
df['Импорт'] = pd.to_numeric(df['Импорт'])

# Данные
production = df['Производство'].values
export = df['Экспорт'].values
import_ = df['Импорт'].values

# Визуализация производства
plt.figure(figsize=(8,5))
plt.hist(production, bins=10, edgecolor='black')
plt.title('Гистограмма производства круглого леса')
plt.xlabel('м³')
plt.ylabel('Частота')
plt.grid(alpha=0.3)
plt.savefig('figures2/hist_production.png')
plt.show()

# Топ 10 стран по производству круглого леса
top10 = df.sort_values('Производство', ascending=False).head(10)

plt.figure(figsize=(10,5))
plt.bar(top10['Страна'], top10['Производство'])
plt.xticks(rotation=60, ha='right')
plt.title('ТОП-10 стран по производству')
plt.tight_layout()
plt.savefig('figures2/top10.png')
plt.show()

# Шапиро-Уилк
shapiro_stat, shapiro_p = stats.shapiro(production)

print("\nШапиро–Уилк")
print(f"p-value: {shapiro_p:.5f}")

# Колмогоров-Смирнов
mean = np.mean(production)
std = np.std(production, ddof=1)
z = (production - mean) / std

ks_stat, ks_p = stats.kstest(z, 'norm')

print("\nКолмогоров–Смирнов")
print(f"p-value: {ks_p:.5f}")

# Спирмен
spearman_corr, spearman_p = stats.spearmanr(production, export)

print("\nПроизводство vs Экспорт")
print(f"r = {spearman_corr:.4f}, p = {spearman_p:.5f}")

spearman2, p2 = stats.spearmanr(export, import_)

print("\nЭкспорт и Импорт")
print(f"r = {spearman2:.4f}, p = {p2:.5f}")

# Манн-уитни
median = np.median(production)

group1 = production[production <= median]
group2 = production[production > median]

mw_stat, mw_p = stats.mannwhitneyu(group1, group2, alternative='two-sided')

print("\nМанн–Уитни")
print(f"p-value: {mw_p:.5f}")

# Столбчатая диаграмма экспорта и импорта
plt.figure(figsize=(10,5))
x = np.arange(len(df))

plt.bar(x - 0.2, export, width=0.4, label='Экспорт')
plt.bar(x + 0.2, import_, width=0.4, label='Импорт')

plt.xticks(x, df['Страна'], rotation=90)
plt.title('Сравнение экспорта и импорта по странам')
plt.xlabel('Страны')
plt.ylabel('м³')
plt.legend()
plt.tight_layout()
plt.savefig('figures2/export_import_bar.png')
plt.show()


# круговая диаграмма (топ 10 стран по экспорту)
top_export = df.sort_values('Экспорт', ascending=False).head(10)

plt.figure(figsize=(7,7))
plt.pie(top_export['Экспорт'],
        labels=top_export['Страна'],
        autopct='%1.1f%%')

plt.title('Доля стран в мировом экспорте (ТОП-10)')
plt.savefig('figures2/pie_export.png')
plt.show()

# Дополнительный критерий - Кендалл
kendall_corr, kendall_p = stats.kendalltau(production, export)

print("\nКендалл (производство и экспорт)")
print(f"tau = {kendall_corr:.4f}, p = {kendall_p:.5f}")

# Результат
print("\nВЫВОД")

if shapiro_p < 0.05 and ks_p < 0.05:
    print("Распределение не является нормальным")

if spearman_p < 0.05:
    print("Есть связь между производством и экспортом")

if p2 < 0.05:
    print("Есть связь между экспортом и импортом")

if mw_p < 0.05:
    print("Группы статистически различаются")

print("Данные неоднородные → используем непараметрические методы")