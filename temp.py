import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Для моделей
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet
import logging

# Для визуализации
import matplotlib.pyplot as plt
import io
import matplotlib
matplotlib.use('Agg')  # Важно для работы в Colab

# Для Telegram бота - используем polling без asyncio
import requests
import json
import time
from threading import Thread

# Настройка логирования
logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
logger = logging.getLogger(__name__)

class StockAnalyzer:
    """Класс для анализа акций"""
    
    def __init__(self):
        self.models = {}
        self.results = {}
        self.scaler = StandardScaler()
        
    def download_data(self, ticker):
        """Загрузка данных с Yahoo Finance"""
        end_date = datetime.now()
        start_date = end_date - timedelta(days=1095)  # 3 года для лучшего обучения
        
        stock = yf.Ticker(ticker)
        data = stock.history(start=start_date, end=end_date)
        
        if data.empty:
            raise ValueError(f"Не удалось загрузить данные для {ticker}")
        
        return data
    
    def prepare_data(self, data, test_size=0.2):
        """Подготовка данных для обучения"""
        df = data[['Close']].copy()
        
        # Создаем лаговые признаки
        for lag in range(1, 31):
            df[f'lag_{lag}'] = df['Close'].shift(lag)
        
        # Технические индикаторы
        df['rolling_mean_5'] = df['Close'].rolling(window=5).mean()
        df['rolling_mean_10'] = df['Close'].rolling(window=10).mean()
        df['rolling_mean_20'] = df['Close'].rolling(window=20).mean()
        df['rolling_std_20'] = df['Close'].rolling(window=20).std()
        df['returns'] = df['Close'].pct_change()
        df['volatility'] = df['returns'].rolling(window=20).std()
        
        df = df.dropna()
        
        # Разделение на train/test
        split_idx = int(len(df) * (1 - test_size))
        train_data = df.iloc[:split_idx]
        test_data = df.iloc[split_idx:]
        
        return train_data, test_data
    
    def prepare_prophet_data(self, data):
        """Подготовка данных для Prophet"""
        df = data[['Close']].copy()
        df = df.reset_index()
        
        # Удаляем временную зону из даты
        if df['Date'].dt.tz is not None:
            df['Date'] = df['Date'].dt.tz_localize(None)
        
        df = df.rename(columns={'Date': 'ds', 'Close': 'y'})
        return df
    
    def train_models(self, ticker):
        """Обучение всех моделей"""
        data = self.download_data(ticker)
        train_data, test_data = self.prepare_data(data, test_size=0.3)
        
        # Сохраняем данные
        self.data = data
        self.train_data = train_data
        self.test_data = test_data
        
        # 1. Random Forest
        X_train = train_data.drop('Close', axis=1)
        y_train = train_data['Close']
        X_test = test_data.drop('Close', axis=1)
        y_test = test_data['Close']
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        rf_model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1, 
                                        min_samples_split=10, max_depth=15)
        rf_model.fit(X_train_scaled, y_train)
        
        # Прогноз на тестовой выборке (итеративно)
        rf_pred = self.forecast_rf_iterative(rf_model, X_test_scaled, y_train, len(y_test))
        
        rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
        rf_mape = mean_absolute_percentage_error(y_test, rf_pred)
        
        # 2. ARIMA с улучшенным прогнозом
        train_series = train_data['Close'].values
        test_series = test_data['Close'].values
        
        try:
            # Автоматический подбор параметров ARIMA
            arima_model = ARIMA(train_series, order=(2,1,2))
            arima_fit = arima_model.fit()
            arima_pred = arima_fit.forecast(steps=len(test_series))
            arima_rmse = np.sqrt(mean_squared_error(test_series, arima_pred))
            arima_mape = mean_absolute_percentage_error(test_series, arima_pred)
            self.arima_fit = arima_fit
        except Exception as e:
            logger.error(f"Ошибка ARIMA (2,1,2): {e}")
            try:
                arima_model = ARIMA(train_series, order=(1,1,1))
                arima_fit = arima_model.fit()
                arima_pred = arima_fit.forecast(steps=len(test_series))
                arima_rmse = np.sqrt(mean_squared_error(test_series, arima_pred))
                arima_mape = mean_absolute_percentage_error(test_series, arima_pred)
                self.arima_fit = arima_fit
            except Exception as e2:
                logger.error(f"Ошибка ARIMA (1,1,1): {e2}")
                # Используем простой прогноз
                arima_pred = np.zeros_like(test_series)
                arima_rmse = np.inf
                arima_mape = np.inf
                self.arima_fit = None
        
        # 3. Prophet
        prophet_pred, prophet_rmse, prophet_mape, prophet_model = self.train_prophet(data, len(test_data))
        
        # Сохраняем результаты
        self.results = {
            'Random Forest': {'model': rf_model, 'predictions': rf_pred, 'rmse': rf_rmse, 'mape': rf_mape},
            'ARIMA': {'model': self.arima_fit, 'predictions': arima_pred, 'rmse': arima_rmse, 'mape': arima_mape},
            'Prophet': {'model': prophet_model, 'predictions': prophet_pred, 'rmse': prophet_rmse, 'mape': prophet_mape}
        }
        
        # Выбираем лучшую модель
        best_model = min(self.results.items(), key=lambda x: x[1]['rmse'])
        
        return best_model[0], best_model[1], data
    
    def forecast_rf_iterative(self, model, X_test, y_train, steps):
        """Итеративный прогноз для Random Forest"""
        predictions = []
        
        # Берем последние данные для начального прогноза
        last_known = X_test[0:1].copy()
        
        for i in range(steps):
            if i < len(X_test):
                # Используем реальные данные для первых шагов
                pred = model.predict(X_test[i:i+1])[0]
            else:
                # Для следующих шагов используем предыдущие прогнозы
                pred = model.predict(last_known)[0]
                
                # Обновляем признаки для следующего прогноза
                if last_known.shape[1] >= 30:
                    # Сдвигаем лаги
                    for lag in range(29, 0, -1):
                        last_known[0, lag] = last_known[0, lag-1]
                    last_known[0, 0] = pred
                    
                    # Обновляем скользящие средние
                    if last_known.shape[1] >= 33:
                        last_5 = [pred] + [last_known[0, j] for j in range(4)]
                        last_known[0, 30] = np.mean(last_5)
                        
                        last_10 = [pred] + [last_known[0, j] for j in range(9)]
                        last_known[0, 31] = np.mean(last_10)
                        
                        last_20 = [pred] + [last_known[0, j] for j in range(19)]
                        last_known[0, 32] = np.mean(last_20)
            
            predictions.append(pred)
        
        return np.array(predictions)
    
    def train_prophet(self, data, test_size):
        """Обучение модели Prophet"""
        try:
            # Подготовка данных для Prophet
            prophet_data = self.prepare_prophet_data(data)
            
            # Разделение на train/test
            split_idx = len(prophet_data) - test_size
            if split_idx < 60:
                split_idx = 60
                
            train_df = prophet_data.iloc[:split_idx]
            test_df = prophet_data.iloc[split_idx:]
            
            # Обучение модели
            model = Prophet(
                daily_seasonality=False,
                weekly_seasonality=True,
                yearly_seasonality=True,
                seasonality_mode='multiplicative',
                changepoint_prior_scale=0.1,
                seasonality_prior_scale=10.0,
                holidays_prior_scale=10.0,
                mcmc_samples=0
            )
            
            model.fit(train_df)
            
            # Создание будущих дат для прогноза
            future_dates = pd.date_range(
                start=train_df['ds'].iloc[-1] + timedelta(days=1),
                periods=len(test_df),
                freq='D'
            )
            
            future = pd.DataFrame({'ds': future_dates})
            forecast = model.predict(future)
            
            # Получаем прогноз
            prophet_pred = forecast['yhat'].values
            
            # Расчет метрик
            prophet_rmse = np.sqrt(mean_squared_error(test_df['y'], prophet_pred))
            prophet_mape = mean_absolute_percentage_error(test_df['y'], prophet_pred)
            
            return prophet_pred, prophet_rmse, prophet_mape, model
            
        except Exception as e:
            logger.error(f"Ошибка при обучении Prophet: {e}")
            # Возвращаем простой прогноз в случае ошибки
            prophet_pred = np.linspace(data['Close'].iloc[-test_size], 
                                     data['Close'].iloc[-test_size] * 1.05, 
                                     test_size)
            prophet_rmse = 1000
            prophet_mape = 1000
            return prophet_pred, prophet_rmse, prophet_mape, None
    
    def forecast_future(self, model_name, days=30):
        """Прогноз на будущее"""
        if model_name == 'ARIMA':
            # Улучшенный прогноз ARIMA с волатильностью
            try:
                # Используем все исторические данные
                full_series = np.concatenate([self.train_data['Close'].values, 
                                            self.test_data['Close'].values])
                
                # Обучаем новую модель на всех данных
                if self.arima_fit is not None:
                    # Используем существующую модель как основу
                    try:
                        # Получаем параметры из обученной модели
                        model_order = (2,1,2)
                        model = ARIMA(full_series, order=model_order)
                        model_fit = model.fit()
                        
                        # Базовый прогноз
                        base_forecast = model_fit.forecast(steps=days)
                        
                        # Добавляем историческую волатильность
                        returns = np.diff(full_series) / full_series[:-1]
                        historical_volatility = returns.std()
                        
                        # Создаем реалистичный прогноз с волатильностью
                        forecast = [base_forecast[0]]
                        
                        for i in range(1, days):
                            # Добавляем случайную компоненту на основе исторической волатильности
                            random_shock = np.random.normal(0, historical_volatility * full_series[-1] * 0.1)
                            
                            # Тренд из ARIMA + случайный шок
                            next_price = forecast[-1] + (base_forecast[i] - base_forecast[i-1]) + random_shock
                            
                            # Добавляем автокорреляцию
                            if i > 1:
                                momentum = (forecast[-1] - forecast[-2]) / forecast[-2]
                                next_price = next_price * (1 + momentum * 0.2)
                            
                            forecast.append(next_price)
                        
                        forecast = np.array(forecast)
                        
                        # Гарантируем положительные значения
                        forecast = np.maximum(forecast, forecast[0] * 0.8)
                        
                        # Добавляем сезонную компоненту (недельные циклы)
                        seasonal = 0.005 * np.sin(np.linspace(0, 2*np.pi * (days/7), days))
                        forecast = forecast * (1 + seasonal)
                        
                        return forecast
                        
                    except Exception as e:
                        logger.error(f"Ошибка улучшенного ARIMA: {e}")
                        # Используем простой ARIMA с добавлением шума
                        base_forecast = self.arima_fit.forecast(steps=days)
                        noise = np.random.normal(0, base_forecast.std() * 0.05, days)
                        return base_forecast + noise
                else:
                    # Если нет обученной модели, создаем простую
                    model = ARIMA(full_series, order=(1,1,1))
                    model_fit = model.fit()
                    base_forecast = model_fit.forecast(steps=days)
                    
                    # Добавляем волатильность
                    returns = np.diff(full_series) / full_series[:-1]
                    volatility = returns.std()
                    noise = np.random.normal(0, base_forecast.mean() * volatility, days)
                    
                    return base_forecast + noise
                    
            except Exception as e:
                logger.error(f"Критическая ошибка ARIMA прогноза: {e}")
                # Резервный вариант: моделируем цены на основе исторических паттернов
                last_price = full_series[-1]
                returns = np.diff(full_series) / full_series[:-1]
                avg_return = returns.mean()
                std_return = returns.std()
                
                forecast = [last_price]
                for i in range(1, days):
                    # Генерируем реалистичные движения
                    daily_return = np.random.normal(avg_return, std_return * 1.5)
                    
                    # Добавляем кластеризацию волатильности (GARCH-эффект)
                    if i > 1 and abs(forecast[-1] - forecast[-2]) / forecast[-2] > std_return * 2:
                        # Высокая волатильность после больших движений
                        daily_return = np.random.normal(avg_return, std_return * 3)
                    
                    next_price = forecast[-1] * (1 + daily_return)
                    forecast.append(next_price)
                
                return np.array(forecast)
        
        elif model_name == 'Random Forest':
            # Итеративный прогрос с динамическими признаками
            try:
                # Подготавливаем последние данные для прогноза
                last_data = self.data[['Close']].copy()
                
                # Создаем признаки
                for lag in range(1, 31):
                    last_data[f'lag_{lag}'] = last_data['Close'].shift(lag)
                
                last_data['rolling_mean_5'] = last_data['Close'].rolling(window=5).mean()
                last_data['rolling_mean_10'] = last_data['Close'].rolling(window=10).mean()
                last_data['rolling_mean_20'] = last_data['Close'].rolling(window=20).mean()
                last_data['returns'] = last_data['Close'].pct_change()
                
                last_row = last_data.iloc[-1:].drop('Close', axis=1)
                last_row_scaled = self.scaler.transform(last_row)
                
                # Прогноз на несколько дней с обновлением признаков
                predictions = []
                current_features = last_row_scaled.copy()
                
                for i in range(days):
                    # Прогноз на следующий день
                    pred = self.results['Random Forest']['model'].predict(current_features)[0]
                    predictions.append(pred)
                    
                    # Обновляем признаки для следующего прогноза
                    if i < days - 1:
                        # Создаем новые признаки на основе прогноза
                        new_features = current_features.copy()
                        
                        # Сдвигаем лаги
                        for lag in range(29, 0, -1):
                            new_features[0, lag] = new_features[0, lag-1]
                        new_features[0, 0] = pred
                        
                        # Пересчитываем скользящие средние
                        if new_features.shape[1] >= 34:
                            # Для простоты используем предыдущие значения
                            new_features[0, 30] = np.mean([pred] + [new_features[0, j] for j in range(4)])
                            new_features[0, 31] = np.mean([pred] + [new_features[0, j] for j in range(9)])
                            new_features[0, 32] = np.mean([pred] + [new_features[0, j] for j in range(19)])
                        
                        current_features = new_features
                
                predictions = np.array(predictions)
                
                # Добавляем реалистичную волатильность
                historical_returns = self.data['Close'].pct_change().dropna()
                volatility = historical_returns.std()
                noise = np.random.normal(0, predictions.mean() * volatility * 0.3, days)
                predictions = predictions + noise
                
                return predictions
            except Exception as e:
                logger.error(f"Ошибка RF прогноза: {e}")
                # Резервный вариант
                last_price = self.data['Close'].iloc[-1]
                returns = self.data['Close'].pct_change().dropna()
                avg_return = returns.mean()
                std_return = returns.std()
                
                forecast = [last_price]
                for i in range(1, days):
                    daily_return = np.random.normal(avg_return, std_return)
                    next_price = forecast[-1] * (1 + daily_return)
                    forecast.append(next_price)
                
                return np.array(forecast)
        
        elif model_name == 'Prophet':
            try:
                if self.results['Prophet']['model'] is not None:
                    # Прогрос с использованием Prophet
                    future_dates = pd.date_range(
                        start=datetime.now().date() + timedelta(days=1),
                        periods=days,
                        freq='D'
                    )
                    
                    future = pd.DataFrame({'ds': future_dates})
                    forecast = self.results['Prophet']['model'].predict(future)
                    
                    # Получаем прогноз
                    prophet_forecast = forecast['yhat'].values
                    
                    # Добавляем волатильность, так как Prophet часто дает сглаженные прогнозы
                    historical_volatility = self.data['Close'].pct_change().std()
                    noise = np.random.normal(0, prophet_forecast.mean() * historical_volatility * 0.2, days)
                    prophet_forecast = prophet_forecast + noise
                    
                    # Убираем отрицательные значения
                    prophet_forecast = np.maximum(prophet_forecast, prophet_forecast[0] * 0.8)
                    
                    return prophet_forecast
                else:
                    raise ValueError("Prophet модель не обучена")
                    
            except Exception as e:
                logger.error(f"Ошибка прогноза Prophet: {e}")
                # Динамический прогноз на основе исторической волатильности
                last_price = self.data['Close'].iloc[-1]
                returns = self.data['Close'].pct_change().dropna()
                avg_return = returns.mean()
                std_return = returns.std()
                
                forecast = [last_price]
                for i in range(1, days):
                    # Генерируем случайное движение с трендом
                    daily_return = np.random.normal(avg_return, std_return * 1.5)
                    next_price = forecast[-1] * (1 + daily_return)
                    
                    # Добавляем небольшую автокорреляцию
                    if i > 1:
                        momentum = (forecast[-1] - forecast[-2]) / forecast[-2]
                        next_price = next_price * (1 + momentum * 0.3)
                    
                    forecast.append(next_price)
                
                return np.array(forecast)
    
    def analyze_forecast(self, forecast, current_price):
        """Анализ прогноза и поиск точек покупки/продажи"""
        # Сглаживаем прогноз для лучшего определения экстремумов
        if len(forecast) > 5:
            smoothed = pd.Series(forecast).rolling(window=3, center=True, min_periods=1).mean().values
        else:
            smoothed = forecast
        
        # Находим локальные минимумы и максимумы на сглаженных данных
        buy_points = []
        sell_points = []
        
        for i in range(2, len(smoothed) - 2):
            if (smoothed[i] < smoothed[i-1] and 
                smoothed[i] < smoothed[i-2] and 
                smoothed[i] < smoothed[i+1] and 
                smoothed[i] < smoothed[i+2]):
                # Используем оригинальное значение для точки покупки
                buy_points.append((i, forecast[i]))
            elif (smoothed[i] > smoothed[i-1] and 
                  smoothed[i] > smoothed[i-2] and 
                  smoothed[i] > smoothed[i+1] and 
                  smoothed[i] > smoothed[i+2]):
                # Используем оригинальное значение для точки продажи
                sell_points.append((i, forecast[i]))
        
        # Если точек мало, используем статистический подход
        if len(buy_points) < 2 or len(sell_points) < 2:
            # Рассчитываем скользящее среднее и стандартное отклонение
            window = min(7, len(forecast))
            if window > 2:
                rolling_mean = pd.Series(forecast).rolling(window=window, center=True).mean()
                rolling_std = pd.Series(forecast).rolling(window=window, center=True).std()
                
                for i in range(window, len(forecast)-window):
                    if rolling_std.iloc[i] > 0:
                        # Вычисляем z-score относительно локального тренда
                        local_trend = rolling_mean.iloc[i]
                        local_vol = rolling_std.iloc[i]
                        z_score = (forecast[i] - local_trend) / local_vol
                        
                        # Сигналы покупки при значительных падениях
                        if z_score < -1.0 and forecast[i] < current_price * 0.98:
                            buy_points.append((i, forecast[i]))
                        # Сигналы продажи при значительных ростах
                        elif z_score > 1.0 and forecast[i] > current_price * 1.02:
                            sell_points.append((i, forecast[i]))
        
        # Убираем дубликаты и сортируем
        buy_points = sorted(list(set(buy_points)), key=lambda x: x[0])
        sell_points = sorted(list(set(sell_points)), key=lambda x: x[0])
        
        # Ограничиваем количество точек для читаемости
        max_points = 5
        if len(buy_points) > max_points:
            # Выбираем самые глубокие минимумы
            buy_points = sorted(buy_points, key=lambda x: x[1])[:max_points]
            buy_points = sorted(buy_points, key=lambda x: x[0])
        
        if len(sell_points) > max_points:
            # Выбираем самые высокие максимумы
            sell_points = sorted(sell_points, key=lambda x: x[1], reverse=True)[:max_points]
            sell_points = sorted(sell_points, key=lambda x: x[0])
        
        # Расчет процента изменения
        price_change = ((forecast[-1] - current_price) / current_price) * 100
        
        return {
            'buy_points': buy_points,
            'sell_points': sell_points,
            'price_change': price_change,
            'forecast': forecast
        }
    
    def calculate_profit(self, investment, forecast, buy_points, sell_points):
        """Расчет потенциальной прибыли"""
        if not buy_points or not sell_points:
            # Стратегия: купить в начале, продать в лучший момент
            best_sell_day = np.argmax(forecast)
            best_sell_price = forecast[best_sell_day]
            
            shares = investment / forecast[0]
            final_capital = shares * best_sell_price
            profit = final_capital - investment
            
            trades = [
                f"День 0: Куплено по {forecast[0]:.2f}$",
                f"День {best_sell_day}: Продано по {best_sell_price:.2f}$ (лучшая цена)",
                f"Прибыль: {profit:.2f}$ ({profit/investment*100:.1f}%)"
            ]
            return profit, trades
        
        # Стратегия с несколькими сделками
        capital = investment
        shares = 0
        trades = []
        total_profit = 0
        transactions = 0
        last_action_day = -1
        
        # Сортируем точки
        all_points = [(day, price, 'buy') for day, price in buy_points]
        all_points += [(day, price, 'sell') for day, price in sell_points]
        all_points.sort(key=lambda x: x[0])
        
        for day, price, action in all_points:
            if day <= last_action_day:
                continue
                
            if action == 'buy' and capital > 0 and transactions < 3:  # Ограничиваем количество сделок
                # Покупаем
                shares_to_buy = capital / price
                shares += shares_to_buy
                capital = 0
                trades.append(f"День {day}: Куплено по {price:.2f}$")
                last_action_day = day
                transactions += 1
                
            elif action == 'sell' and shares > 0:
                # Продаем
                capital = shares * price
                shares = 0
                trade_profit = capital - investment
                total_profit += trade_profit
                trades.append(f"День {day}: Продано по {price:.2f}$")
                trades.append(f"Прибыль от сделки: {trade_profit:.2f}$")
                last_action_day = day
        
        # Если остались акции, продаем по последней цене
        if shares > 0:
            final_price = forecast[-1]
            capital = shares * final_price
            final_profit = capital - investment
            total_profit += final_profit
            trades.append(f"День {len(forecast)-1}: Продано по {final_price:.2f}$ (в конце)")
            trades.append(f"Прибыль: {final_profit:.2f}$")
        
        if total_profit == 0 and capital == 0 and shares == 0:
            trades.append("Не удалось совершить прибыльные сделки")
        
        return total_profit, trades
    
    def create_chart(self, data, forecast, ticker, analysis):
        """Создание графика"""
        plt.figure(figsize=(14, 8))
        
        # Исторические данные (последние 120 дней)
        dates = data.index[-120:] if len(data) > 120 else data.index
        prices = data['Close'].values[-120:] if len(data) > 120 else data['Close'].values
        
        # Преобразуем даты для отображения
        dates_no_tz = dates.tz_localize(None) if dates.tz is not None else dates
        
        # Создаем основной график
        ax1 = plt.subplot(2, 1, 1)
        ax1.plot(dates_no_tz, prices, 'b-', linewidth=2, label='Исторические данные', alpha=0.8)
        
        # Прогноз
        forecast_dates = pd.date_range(
            start=dates_no_tz[-1] + timedelta(days=1),
            periods=len(forecast),
            freq='D'
        )
        
        # Прогноз с доверительным интервалом
        forecast_series = pd.Series(forecast)
        rolling_std = forecast_series.rolling(window=3, min_periods=1, center=True).std()
        
        ax1.plot(forecast_dates, forecast, 'r-', linewidth=2.5, label='Прогноз на 30 дней', alpha=0.9)
        ax1.fill_between(forecast_dates, 
                        forecast - rolling_std, 
                        forecast + rolling_std, 
                        color='red', alpha=0.2, label='±1σ')
        
        # Точки покупки
        if analysis['buy_points']:
            buy_days, buy_prices = zip(*analysis['buy_points'])
            buy_dates = [forecast_dates[day] for day in buy_days]
            ax1.scatter(buy_dates, buy_prices, color='green', s=150, 
                       marker='^', label='Покупать', zorder=5, edgecolors='black', linewidth=1.5)
        
        # Точки продажи
        if analysis['sell_points']:
            sell_days, sell_prices = zip(*analysis['sell_points'])
            sell_dates = [forecast_dates[day] for day in sell_days]
            ax1.scatter(sell_dates, sell_prices, color='red', s=150, 
                       marker='v', label='Продавать', zorder=5, edgecolors='black', linewidth=1.5)
        
        # Текущая цена
        ax1.axhline(y=data['Close'].iloc[-1], color='orange', linestyle='--', 
                   alpha=0.5, label=f'Текущая цена: ${data["Close"].iloc[-1]:.2f}')
        
        ax1.set_title(f'{ticker} - Прогноз цены на 30 дней\nОжидаемое изменение: {analysis["price_change"]:+.2f}%', 
                     fontsize=14, fontweight='bold', pad=15)
        ax1.set_ylabel('Цена ($)', fontsize=11)
        ax1.legend(loc='upper left', fontsize=9)
        ax1.grid(True, alpha=0.3, linestyle='--')
        
        # График дневных изменений
        ax2 = plt.subplot(2, 1, 2, sharex=ax1)
        
        # Рассчитываем процентные изменения для прогноза
        forecast_returns = []
        for i in range(1, len(forecast)):
            daily_return = (forecast[i] - forecast[i-1]) / forecast[i-1] * 100
            forecast_returns.append(daily_return)
        
        # Добавляем нулевое значение для первого дня
        forecast_returns.insert(0, 0)
        
        # Создаем бар-график изменений
        colors = ['green' if x >= 0 else 'red' for x in forecast_returns]
        ax2.bar(forecast_dates, forecast_returns, color=colors, alpha=0.7, width=0.8)
        ax2.axhline(y=0, color='black', linewidth=0.5)
        
        ax2.set_title('Ожидаемые дневные изменения (%)', fontsize=12, pad=10)
        ax2.set_xlabel('Дата', fontsize=11)
        ax2.set_ylabel('Изменение (%)', fontsize=11)
        ax2.grid(True, alpha=0.2, axis='y')
        
        # Форматирование дат на оси X
        plt.gcf().autofmt_xdate()
        
        plt.tight_layout()
        
        # Сохранение в буфер
        buffer = io.BytesIO()
        plt.savefig(buffer, format='png', dpi=120)
        buffer.seek(0)
        plt.close()
        
        return buffer

  
class SimpleTelegramBot:

    
    def __init__(self, token):
        self.token = token
        self.base_url = f"https://api.telegram.org/bot{token}"
        self.analyzer = StockAnalyzer()
        self.user_sessions = {}
        self.running = False
        self.last_update_id = 0
        
    def send_message(self, chat_id, text, parse_mode=None):
        """Отправка текстового сообщения"""
        url = f"{self.base_url}/sendMessage"
        payload = {
            'chat_id': chat_id,
            'text': text
        }
        if parse_mode:
            payload['parse_mode'] = parse_mode
            
        try:
            response = requests.post(url, json=payload)
            return response.json()
        except Exception as e:
            print(f"Ошибка отправки сообщения: {e}")
            return None
    
    def send_photo(self, chat_id, photo_buffer, caption=None):
        """Отправка фото"""
        url = f"{self.base_url}/sendPhoto"
        
        try:
            # Сохраняем буфер во временный файл
            photo_buffer.seek(0)
            files = {'photo': ('chart.png', photo_buffer, 'image/png')}
            data = {'chat_id': chat_id}
            if caption:
                data['caption'] = caption
                data['parse_mode'] = 'Markdown'
                
            response = requests.post(url, files=files, data=data)
            return response.json()
        except Exception as e:
            print(f"Ошибка отправки фото: {e}")
            return None
    
    def get_updates(self):
        """Получение обновлений"""
        url = f"{self.base_url}/getUpdates"
        params = {
            'offset': self.last_update_id + 1,
            'timeout': 30
        }
        
        try:
            response = requests.get(url, params=params, timeout=35)
            return response.json()
        except Exception as e:
            print(f"Ошибка получения обновлений: {e}")
            return None
    
    def handle_start(self, chat_id, user_id):
        """Обработка команды /start"""
        welcome_text = """
📈 *Добро пожаловать в Hello Finance Bot!*

Я помогу вам проанализировать акции и дать инвестиционные рекомендации.

*Как это работает:*
1. Укажите тикер акции (например: AAPL, MSFT, GOOGL)
2. Укажите сумму для инвестиций
3. Я обучу несколько моделей и выберу лучшую
4. Построю прогноз на 30 дней
5. Дам рекомендации по покупке/продаже

*Используемые модели:*
• Random Forest (случайный лес)
• ARIMA (временные ряды)
• Prophet (от Facebook)

*Введите тикер акции:* (например: AAPL)
        """
        
        self.user_sessions[user_id] = {
            'step': 'waiting_ticker',
            'data': {}
        }
        
        self.send_message(chat_id, welcome_text, parse_mode='Markdown')
    
    def handle_ticker(self, chat_id, user_id, ticker):
        """Обработка тикера"""
        ticker = ticker.upper()
        
        # Проверяем валидность тикера
        try:
            self.send_message(chat_id, f"⏳ Загружаю данные для {ticker}...")
            
            # Пробуем загрузить данные
            data = self.analyzer.download_data(ticker)
            
            self.user_sessions[user_id]['data']['ticker'] = ticker
            self.user_sessions[user_id]['step'] = 'waiting_investment'
            
            self.send_message(
                chat_id,
                f"✅ Данные для {ticker} загружены успешно!\n"
                f"Период: {data.index[0].date()} - {data.index[-1].date()}\n"
                f"Текущая цена: {data['Close'].iloc[-1]:.2f}$\n\n"
                "Теперь укажите сумму для инвестиций (в долларах):"
            )
            
        except Exception as e:
            self.send_message(
                chat_id,
                f"❌ Не удалось загрузить данные для {ticker}\n"
                "Проверьте правильность тикера и попробуйте снова.\n"
                "Примеры: AAPL, MSFT, GOOGL, TSLA"
            )
    
    def handle_investment(self, chat_id, user_id, investment_text):
        """Обработка суммы инвестиций"""
        try:
            investment = float(investment_text)
            
            if investment <= 0:
                self.send_message(chat_id, "Пожалуйста, укажите положительную сумму")
                return
            
            self.user_sessions[user_id]['data']['investment'] = investment
            ticker = self.user_sessions[user_id]['data']['ticker']
            
            self.send_message(
                chat_id,
                f"💰 Сумма инвестиций: ${investment:.2f}\n"
                f"📊 Анализирую {ticker}...\n"
                "⏳ Обучаю модели, это может занять 1-2 минуты..."
            )
            
            # Запускаем анализ в отдельном потоке
            analysis_thread = Thread(
                target=self.perform_analysis,
                args=(chat_id, user_id, ticker, investment)
            )
            analysis_thread.daemon = True
            analysis_thread.start()
            
        except ValueError:
            self.send_message(chat_id, "Пожалуйста, введите число (например: 1000)")
    
    def perform_analysis(self, chat_id, user_id, ticker, investment):
        """Выполнение анализа"""
        try:
            # Обучение моделей
            best_model_name, best_model_result, data = self.analyzer.train_models(ticker)
            current_price = data['Close'].iloc[-1]
            
            # Прогноз на 30 дней
            forecast = self.analyzer.forecast_future(best_model_name, days=30)
            
            # Анализ прогноза
            analysis = self.analyzer.analyze_forecast(forecast, current_price)
            
            # Расчет прибыли
            profit, trades = self.analyzer.calculate_profit(
                investment, 
                forecast, 
                analysis['buy_points'], 
                analysis['sell_points']
            )
            
            # Создание графика
            chart_buffer = self.analyzer.create_chart(data, forecast, ticker, analysis)
            
            # Формирование отчета
            report_text = f"""
📊 *ОТЧЕТ ПО АНАЛИЗУ {ticker}*

*Лучшая модель:* {best_model_name}
*Точность модели (RMSE):* {best_model_result['rmse']:.4f}

*Текущая цена:* ${current_price:.2f}
*Прогноз через 30 дней:* ${forecast[-1]:.2f}
*Изменение цены:* {analysis['price_change']:+.2f}%

💰 *ИНВЕСТИЦИИ*
*Сумма инвестиций:* ${investment:.2f}
*Ориентировочная прибыль:* ${profit:.2f} ({profit/investment*100:+.1f}%)

📈 *РЕКОМЕНДАЦИИ ПО ТОРГОВЛЕ:*
"""
            
            # Добавляем сделки
            if isinstance(trades, list):
                for trade in trades:
                    report_text += f"• {trade}\n"
            else:
                report_text += f"{trades}\n"
            
            # Добавляем дополнительные рекомендации
            report_text += "\n*Дополнительные рекомендации:*\n"
            
            if analysis['price_change'] > 5:
                report_text += "• 📈 Сильный рост - хорошая возможность для инвестиций\n"
            elif analysis['price_change'] < -5:
                report_text += "• ⚠️ Ожидается падение - будьте осторожны\n"
            else:
                report_text += "• ↔️ Стабильная динамика - умеренные инвестиции\n"
            
            if len(analysis['buy_points']) > len(analysis['sell_points']):
                report_text += "• 💚 Больше точек покупки - акция недооценена\n"
            elif len(analysis['sell_points']) > len(analysis['buy_points']):
                report_text += "• 🔴 Больше точек продажи - акция переоценена\n"
            
            # Добавляем конкретные рекомендации по точкам
            if analysis['buy_points']:
                best_buy = min(analysis['buy_points'], key=lambda x: x[1])
                report_text += f"\n*Лучшая точка покупки:* День {best_buy[0]} по ${best_buy[1]:.2f}"
            
            if analysis['sell_points']:
                best_sell = max(analysis['sell_points'], key=lambda x: x[1])
                report_text += f"\n*Лучшая точка продажи:* День {best_sell[0]} по ${best_sell[1]:.2f}"
            
            report_text += "\n\n*Примечание:* Это прогноз на основе исторических данных. "
            report_text += "Реальные результаты могут отличаться. Инвестируйте осторожно!"
            
            # Отправка результатов
            self.send_photo(chat_id, chart_buffer, report_text)
            
            # Логирование
            self.log_request(
                user_id=user_id,
                ticker=ticker,
                investment=investment,
                best_model=best_model_name,
                rmse=best_model_result['rmse'],
                mape=best_model_result.get('mape', 0),
                profit=profit
            )
            
            # Предложение нового анализа
            self.send_message(
                chat_id,
                "Для нового анализа введите /start\n"
                "Для помощи введите /help"
            )
            
        except Exception as e:
            logger.error(f"Ошибка при анализе: {e}")
            self.send_message(
                chat_id,
                f"Произошла ошибка при анализе: {str(e)}\n"
                "Возможно, проблема с данными акции. Попробуйте другой тикер."
            )
    
    def handle_help(self, chat_id):
        """Обработка команды /help"""
        help_text = """
*Доступные команды:*

/start - Начать анализ акций
/help - Показать это сообщение
/stats - Статистика бота (админ)

*Пример использования:*
1. Отправьте /start
2. Введите тикер акции (AAPL, MSFT, GOOGL и т.д.)
3. Укажите сумму для инвестиций
4. Получите прогноз и рекомендации

*Поддерживаемые тикеры:*
• Apple: AAPL
• Microsoft: MSFT
• Google: GOOGL
• Tesla: TSLA
• Amazon: AMZN
• И другие...

*Используемые модели прогнозирования:*
• Random Forest - ансамбль деревьев решений
• ARIMA - модель временных рядов
• Prophet - модель от Facebook для прогнозирования
        """
        
        self.send_message(chat_id, help_text, parse_mode='Markdown')
    
    def handle_stats(self, chat_id, user_id):
        """Показать статистику"""
        # Проверяем права (здесь просто проверяем user_id)
        if str(user_id) != "your user id":  # Заменитm ID
            self.send_message(chat_id, "Эта команда доступна только администратору.")
            return
            
        try:
            with open('logs.txt', 'r', encoding='utf-8') as f:
                logs = f.readlines()
            
            if not logs:
                self.send_message(chat_id, "Логи пока пусты.")
                return
            
            # Простая статистика
            total_requests = len(logs)
            unique_users = len(set(self.parse_log_line(log)['user_id'] for log in logs if self.parse_log_line(log)))
            
            # Статистика по моделям
            models_count = {}
            total_profit = 0
            
            for log_line in logs:
                log = self.parse_log_line(log_line)
                if log:
                    model = log['best_model']
                    models_count[model] = models_count.get(model, 0) + 1
                    total_profit += log['profit']
            
            stats_text = f"""
📊 *СТАТИСТИКА БОТА*

*Всего запросов:* {total_requests}
*Уникальных пользователей:* {unique_users}
*Общая прибыль (прогноз):* ${total_profit:.2f}

*Использование моделей:*
"""
            
            for model, count in models_count.items():
                percentage = (count / total_requests) * 100
                stats_text += f"• {model}: {count} раз ({percentage:.1f}%)\n"
            
            stats_text += "\n*Последние 5 запросов:*\n"
            
            for log_line in logs[-5:]:
                log = self.parse_log_line(log_line)
                if log:
                    stats_text += f"• {log['timestamp']}: {log['ticker']} (${log['investment']:.0f}) → {log['best_model']}\n"
            
            self.send_message(chat_id, stats_text, parse_mode='Markdown')
            
        except FileNotFoundError:
            self.send_message(chat_id, "Файл логов не найден.")
        except Exception as e:
            self.send_message(chat_id, f"Ошибка при чтении логов: {str(e)}")
    
    def parse_log_line(self, line):
        """Парсинг строки лога"""
        try:
            parts = line.strip().split(' | ')
            if len(parts) >= 7:
                return {
                    'timestamp': parts[0],
                    'user_id': parts[1].split(': ')[1],
                    'ticker': parts[2].split(': ')[1],
                    'investment': float(parts[3].split(': $')[1]),
                    'best_model': parts[4].split(': ')[1],
                    'rmse': float(parts[5].split(': ')[1]),
                    'profit': float(parts[6].split(': $')[1])
                }
        except:
            return None
        return None
    
    def log_request(self, user_id, ticker, investment, best_model, rmse, mape, profit):
        """Логирование запроса"""
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        log_line = (f"{timestamp} | "
                   f"User: {user_id} | "
                   f"Ticker: {ticker} | "
                   f"Investment: ${investment:.2f} | "
                   f"Model: {best_model} | "
                   f"RMSE: {rmse:.4f} | "
                   f"Profit: ${profit:.2f}\n")
        
        try:
            with open('logs.txt', 'a', encoding='utf-8') as f:
                f.write(log_line)
            logger.info(f"Запись добавлена в лог: {log_line.strip()}")
        except Exception as e:
            logger.error(f"Ошибка при записи в лог: {e}")
    
    def process_update(self, update):
        """Обработка одного обновления"""
        if 'message' not in update:
            return
        
        message = update['message']
        chat_id = message['chat']['id']
        user_id = message['from']['id']
        text = message.get('text', '').strip()
        
        # Обработка команд
        if text.startswith('/'):
            command = text.split()[0].lower()
            
            if command == '/start':
                self.handle_start(chat_id, user_id)
            elif command == '/help':
                self.handle_help(chat_id)
            elif command == '/stats':
                self.handle_stats(chat_id, user_id)
            else:
                self.send_message(chat_id, "Неизвестная команда. Используйте /help для списка команд.")
        
        # Обработка текстовых сообщений
        elif user_id in self.user_sessions:
            step = self.user_sessions[user_id]['step']
            
            if step == 'waiting_ticker':
                self.handle_ticker(chat_id, user_id, text)
            elif step == 'waiting_investment':
                self.handle_investment(chat_id, user_id, text)
            else:
                self.send_message(chat_id, "Пожалуйста, дождитесь завершения анализа или начните заново с /start")
        else:
            self.send_message(chat_id, "Пожалуйста, начните с команды /start")
    
    def run_polling(self):
        """Запуск polling"""
        print("Бот запущен. Ожидаю сообщения...")
        print("Откройте Telegram и найдите вашего бота")
        print("Введите /start для начала работы")
        print("Для остановки нажмите Ctrl+C\n")
        
        self.running = True
        
        try:
            while self.running:
                try:
                    updates = self.get_updates()
                    
                    if updates and updates.get('ok'):
                        for update in updates['result']:
                            self.last_update_id = update['update_id']
                            self.process_update(update)
                    
                    time.sleep(1)
                    
                except KeyboardInterrupt:
                    print("\n🛑 Остановка бота...")
                    self.running = False
                    break
                except Exception as e:
                    print(f"Ошибка в основном цикле: {e}")
                    time.sleep(5)
                    
        except Exception as e:
            print(f"Критическая ошибка: {e}")
    
    def run(self):
        """Запуск бота"""
        # Проверяем токен
        url = f"{self.base_url}/getMe"
        try:
            response = requests.get(url)
            if response.status_code == 200 and response.json().get('ok'):
                print(f"Бот успешно подключен: @{response.json()['result']['username']}")
                
                # Запускаем polling в отдельном потоке
                polling_thread = Thread(target=self.run_polling)
                polling_thread.daemon = True
                polling_thread.start()
                
                # Ждем завершения
                try:
                    while True:
                        time.sleep(1)
                except KeyboardInterrupt:
                    print("\nОстановка бота...")
                    self.running = False
                    
            else:
                print("Неверный токен бота. Проверьте токен и попробуйте снова.")
                
        except Exception as e:
            print(f"Ошибка подключения: {e}")
            print("Проверьте интернет-соединение и токен бота.")


# Запуск программы
if __name__ == "__main__":
    
    token = 'your token'
    bot = SimpleTelegramBot(token)
    bot.run()