import streamlit as st
import pandas as pd
import numpy as np
import joblib
import xgboost as xgb
from datetime import datetime

# Настройка страницы
st.set_page_config(page_title="Greenhouse Climate Control", page_icon="🌿", layout="centered")

# Словарь переводов общего интерфейса
LANGUAGES = {
    "Русский": {
        "title": "Управление отоплением теплицы 🌿🌡️",
        "subtitle": "Интеллектуальная система прогнозирования целевой температуры (Tair)",
        "sidebar_header": "📝 Входные данные с датчиков",
        "hour": "Час суток",
        "month": "Месяц",
        "day": "День месяца",
        "dayofweek": "День недели",
        "days_list": ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"],
        "sub_features": "Параметры микроклимата теплицы:",
        "calc_btn": "Рассчитать целевую температуру",
        "result_success": "### Прогноз целевой температуры (Tair): {:.2f} °C",
        "warn_low": "⚠️ Прогноз ниже нормы. Рекомендуется активировать подогрев теплицы!",
        "info_normal": "✅ Температура в пределах нормы. Дополнительный обогрев не требуется.",
        "unknown_feature": "Параметр"
    },
    "Тоҷикӣ": {
        "title": "Идоракунии гармидиҳии гармхона 🌿🌡️",
        "subtitle": "Системаи зеҳнии пешгӯии ҳарорати мақсаднок (Tair)",
        "sidebar_header": "📝 Маълумоти воридотӣ аз датчикҳо",
        "hour": "Соати шабонарӯз",
        "month": "Моҳ",
        "day": "Рӯзи моҳ",
        "dayofweek": "Рӯзи ҳафта",
        "days_list": ["Дш", "Сш", "Чш", "Пш", "Ҷм", "Шн", "Як"],
        "sub_features": "Параметрҳои микроиқлими гармхона:",
        "calc_btn": "Ҳисоб кардани ҳарорати мақсаднок",
        "result_success": "### Пешгӯии ҳарорати мақсаднок (Tair): {:.2f} °C",
        "warn_low": "⚠️ Пешгӯӣ аз меъёр паст аст. Фурӯзон кардани гармидиҳӣ тавсия дода мешавад!",
        "info_normal": "✅ Ҳарорат дар доираи меъёр аст. Гармидиҳии иловагӣ талаб карда намешавад.",
        "unknown_feature": "Параметри"
    }
}

# 1. СЛОВАРЬ НАЗВАНИЙ (Строгий порядок от длинных ключей к коротким)
FEATURES_DICTIONARY = {
    # Уставки (Задания для компьютера) — проверяются первыми
    "tairsp": {
        "Русский": "Уставка целевой температуры воздуха в теплице (°C)",
        "Тоҷикӣ": "Нишондиҳандаи танзимшудаи ҳарорати ҳаво дар гармхона (°C)"
    },
    "co2airsp": {
        "Русский": "Уставка целевой концентрации CO2 (ppm)",
        "Тоҷикӣ": "Нишондиҳандаи танзимшудаи CO2 (ppm)"
    },
    "tventwindvip": {
        "Русский": "Заданная температура вентиляции (наветренная сторона, °C)",
        "Тоҷикӣ": "Ҳарорати танзимшудаи вентилятсия (тарафи муқобили шамол, °C)"
    },
    "tventleevip": {
        "Русский": "Заданная температура вентиляции (подветренная сторона, °C)",
        "Тоҷикӣ": "Ҳарорати танзимшудаи вентилятсия (тарафи шамол, °C)"
    },
    
    # Конкретные контуры отопления (1 и 2)
    "tpipe1sp": {
        "Русский": "Уставка минимальной температуры труб отопления 1 (°C)",
        "Тоҷикӣ": "Нишондиҳандаи танзимшудаи ҳарорати қубурҳои 1 (°C)"
    },
    "tpipe2sp": {
        "Русский": "Уставка минимальной температуры труб отопления 2 (°C)",
        "Тоҷикӣ": "Нишондиҳандаи танзимшудаи ҳарорати қубурҳои 2 (°C)"
    },
    "pipe1": {
        "Русский": "Температура труб основного контура отопления 1 (°C)",
        "Тоҷикӣ": "Ҳарорати қубурҳои контури асосии гармидиҳии 1 (°C)"
    },
    "pipe2": {
        "Русский": "Температура труб нижнего отопления 2 (°C)",
        "Тоҷикӣ": "Ҳарорати қубурҳои контури поёнии гармидиҳии 2 (°C)"
    },
    "pipe": {
        "Русский": "Температура труб отопления контурная (°C)",
        "Тоҷикӣ": "Ҳарорати қубурҳои гармидиҳӣ (°C)"
    },
    "trail": {
        "Русский": "Температура труб ростового отопления (°C)",
        "Тоҷикӣ": "Ҳарорати қубурҳои гармидиҳии релсӣ (°C)"
    },
    "tvind": {
        "Русский": "Температура подачи теплоносителя (°C)",
        "Тоҷикӣ": "Ҳарорати интиқоли моеъ ба система (°C)"
    },

    # Вентиляция и форточки
    "posventlee": {
        "Русский": "Степень открытия подветренных форточек (%)",
        "Тоҷикӣ": "Дараҷаи кушодашавии тирезаҳои тарафи шамол (%)"
    },
    "posventwind": {
        "Русский": "Степень открытия наветренных форточек (%)",
        "Тоҷикӣ": "Дараҷаи кушодашавии тирезаҳои тарафи муқобили шамол (%)"
    },
    "ventwind": {
        "Русский": "Температура вентиляции с наветренной стороны (°C)",
        "Тоҷикӣ": "Ҳарорати воқеии вентилятсия аз тарафи муқобили шамол (°C)"
    },
    "ventlee": {
        "Русский": "Температура вентиляции с подветренной стороны (°C)",
        "Тоҷикӣ": "Ҳарорати воқеии вентилятсия аз тарафи шамол (°C)"
    },

    # Наружные параметры
    "tairout": {
        "Русский": "Температура наружного воздуха (°C)",
        "Тоҷикӣ": "Ҳарорати ҳавои беруна (°C)"
    },
    "humairout": {
        "Русский": "Влажность наружного воздуха (%)",
        "Тоҷикӣ": "Намии ҳавои беруна (%)"
    },
    "globalrad": {
        "Русский": "Глобальная солнечная радиация (Вт/м²)",
        "Тоҷикӣ": "Радиацияи глобалии офтоб (Вт/м²)"
    },
    "iradout": {
        "Русский": "Интенсивность солнечного излучения (Вт/м²)",
        "Тоҷикӣ": "Шиддати нури офтоб (Вт/м²)"
    },
    "windsp": {
        "Русский": "Скорость ветра снаружи (м/с)",
        "Тоҷикӣ": "Суръати шамол дар берун (м/с)"
    },

    # Базовые внутренние параметры микроклимата
    "co2air": {
        "Русский": "Концентрация углекислого газа CO2 внутри теплицы (ppm)",
        "Тоҷикӣ": "Концентрацияи гази карбонат CO2 дар ҳаво (ppm)"
    },
    "humair": {
        "Русский": "Влажность воздуха внутри теплицы (%)",
        "Тоҷикӣ": "Намии ҳаво дар даруни гармхона (%)"
    },
    "humtop": {
        "Русский": "Влажность воздуха в верхней зоне (%)",
        "Тоҷикӣ": "Намии ҳаво дар қисми болоӣ (%)"
    },
    "humsoil": {
        "Русский": "Влажность почвы / субстрата (%)",
        "Тоҷикӣ": "Намии хок (%)"
    },
    "tair": {
        "Русский": "Температура воздуха внутри теплицы (°C)",
        "Тоҷикӣ": "Ҳарорати ҳаво дар даруни гармхона (°C)"
    },
    "ttc": {
        "Русский": "Температура верхней зоны / кровли (°C)",
        "Тоҷикӣ": "Ҳарорати қисми болоӣ / боми гармхона (°C)"
    },
    "tgrowth": {
        "Русский": "Температура в зоне роста растений (°C)",
        "Тоҷикӣ": "Ҳарорат дар минтақаи рушди растаниҳо (°C)"
    },
    "tsoil": {
        "Русский": "Температура почвы (°C)",
        "Тоҷикӣ": "Ҳарорати хок (°C)"
    }
}

# Кэширование загрузки сохраненных ML-артефактов
@st.cache_resource
def load_models():
    model = joblib.load('xgb_greenhouse_model.pkl')
    scaler = joblib.load('scaler.pkl')
    features = joblib.load('features_list.pkl')
    return model, scaler, features

xgb_model, scaler, features_list = load_models()

# Выбор языка в боковой панели
st.sidebar.markdown("### Language / Забон")
selected_lang = st.sidebar.selectbox("", ["Русский", "Тоҷикӣ"])
lang = LANGUAGES[selected_lang]

# Заголовок приложения
st.title(lang["title"])
st.write(lang["subtitle"])

st.sidebar.header(lang["sidebar_header"])

# Определение текущего времени по умолчанию
current_hour = datetime.now().hour
current_month = datetime.now().month

hour = st.sidebar.slider(lang["hour"], 0, 23, int(current_hour))
month = st.sidebar.slider(lang["month"], 1, 12, int(current_month))
day = st.sidebar.slider(lang["day"], 1, 31, 15)
dayofweek = st.sidebar.selectbox(lang["dayofweek"], 
    options=[0, 1, 2, 3, 4, 5, 6], 
    format_func=lambda x: lang["days_list"][x]
)

# 2. ПОЛНОСТЬЮ ИСПРАВЛЕННЫЙ ЦИКЛ ПОСТРОЕНИЯ ИНТЕРФЕЙСА
st.subheader(lang["sub_features"])

time_features = ['day', 'month', 'dayofweek', 'hour_sin', 'hour_cos']
physical_features = [col for col in features_list if col not in time_features]

input_dict = {}
col1, col2 = st.columns(2)

for i, feature in enumerate(physical_features):
    # Полная очистка латинского имени для сравнения
    feature_clean = str(feature).strip().lower().replace('_', '')
    
    label_text = None
    
    # Поиск соответствия по упорядоченному словарю подстрок
    for key in FEATURES_DICTIONARY:
        if key in feature_clean:
            label_text = FEATURES_DICTIONARY[key][selected_lang]
            break
            
    if not label_text:
        label_text = f"{feature} ({lang['unknown_feature']})"

    # Объединяем понятный текст и исходную латинскую переменную в скобках
    full_label = f"{label_text} ({feature})"

    with col1 if i % 2 == 0 else col2:
        input_dict[feature] = st.number_input(
            label=full_label, 
            value=0.0, 
            format="%.4f"
        )

# Кнопка прогнозирования
if st.button(lang["calc_btn"], type="primary"):
    input_dict['day'] = day
    input_dict['month'] = month
    input_dict['dayofweek'] = dayofweek
    
    input_dict['hour_sin'] = np.sin(2 * np.pi * hour / 24)
    input_dict['hour_cos'] = np.cos(2 * np.pi * hour / 24)
    
    input_df = pd.DataFrame([input_dict])
    input_df = input_df[features_list]
    
    input_scaled = scaler.transform(input_df)
    input_scaled_df = pd.DataFrame(input_scaled, columns=features_list)
    
    prediction = xgb_model.predict(input_scaled_df)[0]
    
    st.success(lang["result_success"].format(prediction))
    
    if prediction < 18.0:
        st.warning(lang["warn_low"])
    else:
        st.info(lang["info_normal"])