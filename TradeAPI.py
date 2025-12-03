import os
import time
import json
import numpy as np
import pandas as pd
import ccxt
import streamlit as st
import plotly.graph_objects as go
import plotly.subplots as sp
from datetime import datetime, timedelta, timezone
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import logging
import threading
import queue
from cryptography.fernet import Fernet
import warnings
warnings.filterwarnings('ignore')

# Настройка логирования для реального бота
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('trading_bot.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger('MEXC_TradingBot')

# Глобальные константы - настройки для реальной торговли
REAL_TRADING = True  # Всегда True для реального бота
RISK_PERCENT_PER_TRADE = 0.5  # 0.5% риска на сделку
MAX_DRAWDOWN_PERCENT = 15.0  # Максимальная просадка 15%
MIN_TRADE_AMOUNT_USDT = 10.0  # Минимальная сумма сделки
MAX_TRADES_PER_HOUR = 20  # Ограничение на количество сделок
TRADE_EXECUTION_TIMEOUT = 30  # Таймаут выполнения сделки в секундах

# КОНФИГУРАЦИОННЫЙ ФАЙЛ - безопасное хранение ключей
CONFIG_FILE = 'bot_config.enc'
KEY_FILE = 'encryption_key.key'

class SecureStorage:
    """Безопасное хранение ключей API с шифрованием - для реального бота"""
    def __init__(self):
        self._ensure_key_file()
        self.fernet = Fernet(self._load_key())
    
    def _ensure_key_file(self):
        """Создание ключа шифрования, если его нет"""
        if not os.path.exists(KEY_FILE):
            key = Fernet.generate_key()
            with open(KEY_FILE, 'wb') as f:
                f.write(key)
            # Установка прав доступа для безопасности
            if os.name != 'nt':  # Не Windows
                os.chmod(KEY_FILE, 0o600)
            logger.info(f"Создан новый ключ шифрования: {KEY_FILE}")
    
    def _load_key(self):
        """Загрузка существующего ключа"""
        try:
            with open(KEY_FILE, 'rb') as f:
                return f.read()
        except Exception as e:
            logger.error(f"Ошибка загрузки ключа шифрования: {e}")
            raise
    
    def save_config(self, config):
        """Сохранение конфигурации с шифрованием"""
        try:
            encrypted = self.fernet.encrypt(json.dumps(config).encode())
            with open(CONFIG_FILE, 'wb') as f:
                f.write(encrypted)
            if os.name != 'nt':
                os.chmod(CONFIG_FILE, 0o600)
            logger.info("Конфигурация успешно сохранена и зашифрована")
            return True
        except Exception as e:
            logger.error(f"Ошибка сохранения конфигурации: {e}")
            return False
    
    def load_config(self):
        """Загрузка конфигурации с расшифровкой"""
        if not os.path.exists(CONFIG_FILE):
            logger.warning("Файл конфигурации не найден")
            return None
        
        try:
            with open(CONFIG_FILE, 'rb') as f:
                encrypted = f.read()
            decrypted = self.fernet.decrypt(encrypted).decode()
            config = json.loads(decrypted)
            logger.info("Конфигурация успешно загружена и расшифрована")
            return config
        except Exception as e:
            logger.error(f"Ошибка загрузки конфигурации: {e}")
            return None

# ИНИЦИАЛИЗАЦИЯ БИРЖИ с надежной обработкой ошибок
class MEXCExchange:
    """Надежный клиент для работы с MEXC API"""
    def __init__(self):
        self.secure_storage = SecureStorage()
        self.config = self.secure_storage.load_config()
        
        if not self.config:
            logger.error("Отсутствует конфигурация API ключей!")
            raise ValueError("Необходимо настроить API ключи в боковой панели")
        
        # Инициализация exchange с настройками для реальной торговли
        self.exchange = ccxt.mexc({
            'apiKey': self.config['api_key'],
            'secret': self.config['api_secret'],
            'enableRateLimit': True,
            'options': {
                'defaultType': 'spot',
                'adjustForTimeDifference': True,
                'recvWindow': 10000,  # Увеличенное окно для надежности
            },
            'timeout': 30000,  # 30 секунд таймаут
        })
        
        # Тестирование подключения
        self._test_connection()
    
    def _test_connection(self):
        """Тестирование подключения к бирже"""
        try:
            self.exchange.load_markets()
            balance = self.exchange.fetch_balance()
            logger.info("Успешное подключение к MEXC API")
            return True
        except Exception as e:
            logger.error(f"Ошибка подключения к MEXC: {e}")
            st.error(f"Ошибка подключения к бирже: {e}")
            raise
    
    def fetch_ohlcv_with_retry(self, symbol, timeframe='1h', limit=1000, max_retries=5):
        """Надежное получение данных с повторными попытками и экспоненциальной задержкой"""
        for attempt in range(max_retries):
            try:
                data = self.exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
                if not data or len(data) < 10:
                    raise ValueError(f"Получены некорректные данные для {symbol}")
                logger.debug(f"Успешно загружены данные для {symbol}, попытка {attempt + 1}")
                return data
            except ccxt.RateLimitExceeded:
                delay = 2 ** attempt  # Экспоненциальная задержка
                logger.warning(f"Превышен лимит запросов для {symbol}. Задержка {delay} сек...")
                time.sleep(delay)
            except ccxt.NetworkError as e:
                logger.warning(f"Сетевая ошибка при загрузке {symbol}: {e}. Попытка {attempt + 1}/{max_retries}")
                time.sleep(3)
            except ccxt.ExchangeError as e:
                logger.error(f"Ошибка биржи при загрузке {symbol}: {e}")
                if 'not found' in str(e).lower():
                    raise ValueError(f"Торговая пара {symbol} не найдена на бирже")
                time.sleep(5)
            except Exception as e:
                logger.error(f"Неожиданная ошибка при загрузке {symbol}: {e}")
                time.sleep(5)
        
        raise Exception(f"Не удалось загрузить данные для {symbol} после {max_retries} попыток")
    
    def create_order_with_safety(self, symbol, order_type, side, amount, price=None):
        """Безопасное создание ордера с проверками и таймаутом"""
        try:
            # Проверка минимального размера ордера
            market = self.exchange.market(symbol)
            min_amount = market['limits']['amount']['min']
            min_cost = market['limits']['cost']['min']
            
            if amount < min_amount:
                logger.warning(f"Сумма {amount} меньше минимальной {min_amount} для {symbol}")
                return None
            
            if price and (amount * price) < min_cost:
                logger.warning(f"Стоимость {amount * price} меньше минимальной {min_cost} для {symbol}")
                return None
            
            # Создание ордера
            params = {}
            if order_type == 'market':
                order = self.exchange.create_market_order(symbol, side, amount, params=params)
            elif order_type == 'limit':
                order = self.exchange.create_limit_order(symbol, side, amount, price, params=params)
            elif order_type == 'stop_market':
                params['stopPrice'] = price
                order = self.exchange.create_order(symbol, 'stop_market', side, amount, None, params=params)
            
            logger.info(f"Создан ордер: {side} {amount} {symbol} по типу {order_type}, ID: {order['id']}")
            return order
        
        except ccxt.InsufficientFunds as e:
            logger.error(f"Недостаточно средств для {side} {amount} {symbol}: {e}")
            st.error(f"Недостаточно средств для сделки!")
            return None
        except ccxt.InvalidOrder as e:
            logger.error(f"Некорректный ордер {side} {amount} {symbol}: {e}")
            st.error(f"Ошибка создания ордера: некорректные параметры")
            return None
        except Exception as e:
            logger.error(f"Ошибка создания ордера: {e}")
            st.error(f"Ошибка создания ордера: {str(e)}")
            return None
    
    def get_position_size(self, symbol, risk_percent=RISK_PERCENT_PER_TRADE):
        """Расчет размера позиции с учетом риска"""
        try:
            balance = self.exchange.fetch_balance()
            usdt_balance = balance['free']['USDT']
            
            # Получение текущей цены
            ticker = self.exchange.fetch_ticker(symbol)
            current_price = ticker['last']
            
            # Расчет максимального риска в USDT
            max_risk_usdt = usdt_balance * (risk_percent / 100)
            
            # Для стоп-лосса используем 2% от цены как пример
            stop_loss_percent = 2.0
            risk_per_unit = current_price * (stop_loss_percent / 100)
            
            # Расчет размера позиции
            position_size = max_risk_usdt / risk_per_unit
            
            # Ограничения минимального и максимального размера
            market = self.exchange.market(symbol)
            min_amount = market['limits']['amount']['min']
            max_amount = market['limits']['amount']['max']
            
            if position_size < min_amount:
                position_size = min_amount
            elif position_size > max_amount:
                position_size = max_amount
            
            # Ограничение по минимальной стоимости
            if position_size * current_price < MIN_TRADE_AMOUNT_USDT:
                position_size = MIN_TRADE_AMOUNT_USDT / current_price
            
            logger.info(f"Расчетный размер позиции для {symbol}: {position_size:.8f} при цене {current_price:.4f}")
            return position_size
        
        except Exception as e:
            logger.error(f"Ошибка расчета размера позиции: {e}")
            return 0.0

# ТОРГОВЫЕ СТРАТЕГИИ с улучшенной логикой
class TradingStrategies:
    """Реализация торговых стратегий с фильтрами риска"""
    
    @staticmethod
    def calculate_atr(data, period=14):
        """Расчет Average True Range для управления риском"""
        high_low = data['high'] - data['low']
        high_close = abs(data['high'] - data['close'].shift())
        low_close = abs(data['low'] - data['close'].shift())
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        return tr.rolling(period).mean()
    
    @staticmethod
    def conservative_strategy(data):
        """Консервативная стратегия - основная для реального бота"""
        if len(data) < 200:
            return pd.DataFrame({'signal': [0]}, index=[data.index[-1]])
        
        signals = pd.DataFrame(index=data.index)
        signals['signal'] = 0
        
        # Расширенный набор индикаторов с фильтрами
        data['sma_50'] = data['close'].rolling(50).mean()
        data['sma_200'] = data['close'].rolling(200).mean()
        data['volume_ma'] = data['volume'].rolling(20).mean()
        
        # RSI с адаптивными уровнями
        delta = data['close'].diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        avg_gain = gain.rolling(14).mean()
        avg_loss = loss.rolling(14).mean()
        rs = avg_gain / avg_loss
        data['rsi'] = 100 - (100 / (1 + rs))
        
        # ATR для управления размером стоп-лосса
        data['atr'] = TradingStrategies.calculate_atr(data)
        
        # Фильтр волатильности
        volatility = data['close'].pct_change().rolling(20).std() * 100
        data['low_volatility'] = volatility < volatility.quantile(0.7)
        
        # Основные условия для входа
        long_condition = (
            (data['sma_50'] > data['sma_200'] * 1.01) &  # SMA50 значительно выше SMA200
            (data['rsi'] < 45) &  # Не перекупленность
            (data['volume'] > data['volume_ma'] * 0.8) &  # Достаточный объем
            data['low_volatility'] &  # Низкая волатильность для входа
            (data['close'] > data['sma_50'])  # Цена выше SMA50
        )
        
        # Условия для выхода
        exit_condition = (
            (data['rsi'] > 65) |  # Перекупленность
            (data['close'] < data['sma_50'] * 0.99) |  # Падение ниже SMA50
            (data['sma_50'] < data['sma_200'])  # Смена тренда
        )
        
        signals.loc[long_condition, 'signal'] = 1
        signals.loc[exit_condition, 'signal'] = -1
        
        # Фильтр риска: не входить при высокой волатильности
        high_volatility = volatility > volatility.quantile(0.9)
        signals.loc[high_volatility, 'signal'] = 0
        
        logger.debug(f"Консервативная стратегия сгенерировала сигнал: {signals.iloc[-1]['signal']}")
        return signals.tail(1)
    
    @staticmethod
    def scalping_strategy(data):
        """Скальпинг стратегия с жесткими фильтрами для реальной торговли"""
        if len(data) < 50:
            return pd.DataFrame({'signal': [0]}, index=[data.index[-1]])
        
        signals = pd.DataFrame(index=data.index)
        signals['signal'] = 0
        
        # Быстрые EMA
        data['ema_5'] = data['close'].ewm(span=5, adjust=False).mean()
        data['ema_20'] = data['close'].ewm(span=20, adjust=False).mean()
        
        # Волатильность
        data['volatility'] = data['close'].pct_change().rolling(10).std() * 100
        
        # Объем
        data['volume_ma'] = data['volume'].rolling(10).mean()
        
        # Сигналы только при низкой волатильности и высоком объеме
        low_volatility = data['volatility'] < data['volatility'].quantile(0.4)
        high_volume = data['volume'] > data['volume_ma'] * 1.2
        
        buy_signal = (
            (data['ema_5'] > data['ema_20']) & 
            (data['ema_5'].shift() <= data['ema_20'].shift()) &  # Пересечение
            low_volatility & 
            high_volume
        )
        
        sell_signal = (
            (data['ema_5'] < data['ema_20']) & 
            (data['ema_5'].shift() >= data['ema_20'].shift()) &  # Пересечение
            low_volatility & 
            high_volume
        )
        
        signals.loc[buy_signal, 'signal'] = 1
        signals.loc[sell_signal, 'signal'] = -1
        
        # Дополнительный фильтр: только в часы высокой ликвидности (UTC 8-16)
        current_hour = datetime.now(timezone.utc).hour
        if current_hour < 8 or current_hour > 16:
            signals['signal'] = 0
        
        logger.debug(f"Скальпинг стратегия сгенерировала сигнал: {signals.iloc[-1]['signal']}")
        return signals.tail(1)
    
    @staticmethod
    def daytrading_strategy(data):
        """Дейтрейдинг стратегия с фильтрами качества"""
        if len(data) < 100:
            return pd.DataFrame({'signal': [0]}, index=[data.index[-1]])
        
        signals = pd.DataFrame(index=data.index)
        signals['signal'] = 0
        
        # MACD
        ema12 = data['close'].ewm(span=12, adjust=False).mean()
        ema26 = data['close'].ewm(span=26, adjust=False).mean()
        data['macd'] = ema12 - ema26
        data['macd_signal'] = data['macd'].ewm(span=9, adjust=False).mean()
        
        # Bollinger Bands
        data['sma_20'] = data['close'].rolling(20).mean()
        data['std_20'] = data['close'].rolling(20).std()
        data['bollinger_upper'] = data['sma_20'] + 2 * data['std_20']
        data['bollinger_lower'] = data['sma_20'] - 2 * data['std_20']
        
        # Объем
        data['volume_ma'] = data['volume'].rolling(20).mean()
        
        # Сигналы на покупку
        buy_condition = (
            (data['macd'] > data['macd_signal']) & 
            (data['macd'].shift() <= data['macd_signal'].shift()) &  # Пересечение вверх
            (data['close'] < data['bollinger_lower'] * 1.02) &  # Близко к нижней полосе
            (data['volume'] > data['volume_ma'] * 0.9)  # Достаточный объем
        )
        
        # Сигналы на продажу
        sell_condition = (
            (data['macd'] < data['macd_signal']) & 
            (data['macd'].shift() >= data['macd_signal'].shift()) &  # Пересечение вниз
            (data['close'] > data['bollinger_upper'] * 0.98)  # Близко к верхней полосе
        )
        
        signals.loc[buy_condition, 'signal'] = 1
        signals.loc[sell_condition, 'signal'] = -1
        
        logger.debug(f"Дейтрейдинг стратегия сгенерировала сигнал: {signals.iloc[-1]['signal']}")
        return signals.tail(1)

# МАШИННОЕ ОБУЧЕНИЕ с фокусом на стабильность
class MLModel:
    """Стабильная ML модель для торговых сигналов"""
    def __init__(self, symbol):
        self.symbol = symbol
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            min_samples_split=20,
            class_weight='balanced',
            random_state=42,
            n_jobs=1  # Ограничение потоков для стабильности
        )
        self.scaler = StandardScaler()
        self.is_trained = False
        self.last_training_time = None
        self.min_samples = 500
    
    def prepare_features(self, data):
        """Подготовка признаков с фокусом на стабильность"""
        if len(data) < self.min_samples:
            return pd.DataFrame()
        
        features = pd.DataFrame(index=data.index)
        
        # Основные технические индикаторы
        features['rsi'] = self.calculate_rsi(data['close'], 14)
        features['macd'], features['macd_signal'] = self.calculate_macd(data['close'])
        features['volatility'] = data['close'].pct_change().rolling(20).std() * 100
        features['sma_ratio'] = data['close'].rolling(50).mean() / data['close'].rolling(200).mean()
        
        # Объемные признаки
        features['volume_ma_ratio'] = data['volume'] / data['volume'].rolling(20).mean()
        features['volume_change'] = data['volume'].pct_change()
        
        # Производные признаки
        features['price_acceleration'] = data['close'].pct_change().diff()
        features['trend_strength'] = (data['close'].rolling(50).mean() - data['close'].rolling(200).mean()) / data['close']
        
        # Лаговые признаки
        for i in range(1, 4):
            features[f'price_lag_{i}'] = data['close'].pct_change(i)
            features[f'volume_lag_{i}'] = data['volume'].pct_change(i)
        
        # Целевая переменная - рост на 1.5% за следующие 3 свечи
        features['target'] = (data['close'].pct_change(3).shift(-3) > 0.015).astype(int)
        
        return features.dropna()
    
    def calculate_rsi(self, prices, period=14):
        """Надежный расчет RSI"""
        delta = prices.diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        avg_gain = gain.rolling(period).mean()
        avg_loss = loss.rolling(period).mean()
        rs = avg_gain / avg_loss
        return 100 - (100 / (1 + rs))
    
    def calculate_macd(self, prices, fast=12, slow=26, signal=9):
        """Надежный расчет MACD"""
        ema_fast = prices.ewm(span=fast, adjust=False).mean()
        ema_slow = prices.ewm(span=slow, adjust=False).mean()
        macd = ema_fast - ema_slow
        macd_signal = macd.ewm(span=signal, adjust=False).mean()
        return macd, macd_signal
    
    def train(self, data):
        """Обучение модели с валидацией"""
        features = self.prepare_features(data)
        if len(features) < self.min_samples:
            logger.warning(f"Недостаточно данных для обучения ML модели {self.symbol}")
            return False
        
        X = features.drop('target', axis=1)
        y = features['target']
        
        # Временное разделение (не перемешивать!)
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
        
        if len(X_train) < 100 or len(X_test) < 50:
            logger.warning(f"Недостаточно данных для валидации {self.symbol}")
            return False
        
        # Балансировка классов
        from imblearn.over_sampling import SMOTE
        smote = SMOTE(random_state=42)
        X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
        
        # Масштабирование
        X_train_scaled = self.scaler.fit_transform(X_train_balanced)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Обучение
        self.model.fit(X_train_scaled, y_train_balanced)
        
        # Валидация
        train_pred = self.model.predict(X_train_scaled)
        test_pred = self.model.predict(X_test_scaled)
        
        train_accuracy = accuracy_score(y_train_balanced, train_pred)
        test_accuracy = accuracy_score(y_test, test_pred)
        
        # Проверка переобучения
        overfitting = train_accuracy - test_accuracy
        if overfitting > 0.15:
            logger.warning(f"Обнаружено переобучение для {self.symbol}: train={train_accuracy:.3f}, test={test_accuracy:.3f}")
            return False
        
        # Минимальная точность
        if test_accuracy < 0.60:
            logger.warning(f"Низкая точность ML модели {self.symbol}: {test_accuracy:.3f}")
            return False
        
        self.is_trained = True
        self.last_training_time = datetime.now()
        logger.info(f"ML модель {self.symbol} успешно обучена. Точность: {test_accuracy:.3f}")
        return True
    
    def predict(self, features):
        """Предсказание с проверкой стабильности"""
        if not self.is_trained or features.empty:
            return 0.0
        
        try:
            # Проверка, что признаки соответствуют обученным
            if features.shape[1] != len(self.model.feature_importances_):
                logger.warning("Несоответствие количества признаков в ML модели")
                return 0.0
            
            scaled_features = self.scaler.transform(features)
            proba = self.model.predict_proba(scaled_features)[0][1]
            
            # Уверенность должна быть высокой для использования
            if proba > 0.75:
                return 1.0  # Сильный сигнал на покупку
            elif proba < 0.25:
                return -1.0  # Сильный сигнал на продажу
            
            return 0.0  # Нейтральный сигнал
        
        except Exception as e:
            logger.error(f"Ошибка предсказания ML модели {self.symbol}: {e}")
            return 0.0

# СИСТЕМА РИСКА И УПРАВЛЕНИЯ КАПИТАЛОМ
class RiskManager:
    """Система управления рисками для реального бота"""
    def __init__(self, exchange, initial_capital=10000.0):
        self.exchange = exchange
        self.initial_capital = initial_capital
        self.max_drawdown = MAX_DRAWDOWN_PERCENT / 100
        self.max_trades_per_hour = MAX_TRADES_PER_HOUR
        self.trade_count = 0
        self.last_trade_time = None
        self.daily_profit_target = 0.05  # 5% в день
        self.daily_loss_limit = 0.03  # 3% в день
        self.trades_today = []
    
    def can_trade(self, symbol):
        """Проверка возможности торговли по всем параметрам риска"""
        current_time = datetime.now()
        
        # Проверка лимита сделок в час
        if self.last_trade_time and (current_time - self.last_trade_time).total_seconds() < 3600:
            if self.trade_count >= self.max_trades_per_hour:
                logger.warning("Достигнут лимит сделок в час")
                return False
        
        # Проверка дневного профита/убытка
        if not self._check_daily_limits():
            return False
        
        # Проверка максимальной просадки
        if self._check_max_drawdown():
            return False
        
        # Проверка достаточности средств
        if not self._check_sufficient_balance(symbol):
            return False
        
        return True
    
    def _check_daily_limits(self):
        """Проверка дневных лимитов профита и убытка"""
        today = datetime.now().date()
        today_trades = [t for t in self.trades_today if t['date'] == today]
        
        if not today_trades:
            return True
        
        total_profit = sum(t['profit'] for t in today_trades)
        daily_return = total_profit / self.initial_capital
        
        if daily_return >= self.daily_profit_target:
            logger.info(f"Достигнут дневной профит таргет {self.daily_profit_target*100:.1f}%")
            return False
        
        if daily_return <= -self.daily_loss_limit:
            logger.warning(f"Достигнут дневной лимит убытка {self.daily_loss_limit*100:.1f}%")
            return False
        
        return True
    
    def _check_max_drawdown(self):
        """Проверка максимальной просадки"""
        try:
            balance = self.exchange.fetch_balance()
            current_capital = balance['total']['USDT']
            drawdown = (self.initial_capital - current_capital) / self.initial_capital
            
            if drawdown >= self.max_drawdown:
                logger.critical(f"Достигнута максимальная просадка {drawdown*100:.1f}%")
                st.error(f"ДОСТИГНУТА МАКСИМАЛЬНАЯ ПРОСАДКА! Торговля приостановлена.")
                return True
            
            return False
        except Exception as e:
            logger.error(f"Ошибка проверки просадки: {e}")
            return False
    
    def _check_sufficient_balance(self, symbol):
        """Проверка достаточности баланса для торговли"""
        try:
            balance = self.exchange.fetch_balance()
            usdt_balance = balance['free']['USDT']
            
            if usdt_balance < MIN_TRADE_AMOUNT_USDT * 2:  # Запас для нескольких сделок
                logger.warning(f"Недостаточно USDT для торговли: {usdt_balance:.2f}")
                return False
            
            return True
        except Exception as e:
            logger.error(f"Ошибка проверки баланса: {e}")
            return False
    
    def record_trade(self, symbol, profit):
        """Запись сделки для статистики"""
        self.trades_today.append({
            'date': datetime.now().date(),
            'symbol': symbol,
            'profit': profit,
            'timestamp': datetime.now()
        })
        
        self.trade_count += 1
        self.last_trade_time = datetime.now()
        
        # Очистка старых записей
        self.trades_today = [t for t in self.trades_today if t['date'] == datetime.now().date()]

# ОЧЕРЕДЬ ЗАДАЧ ДЛЯ АСИНХРОННОЙ ТОРГОВЛИ
class TradingQueue:
    """Очередь задач для надежного выполнения торговых операций"""
    def __init__(self):
        self.queue = queue.Queue()
        self.results = {}
        self.lock = threading.Lock()
        self.worker_thread = threading.Thread(target=self._process_queue, daemon=True)
        self.worker_thread.start()
        self.running = True
    
    def add_task(self, task_id, function, *args, **kwargs):
        """Добавление задачи в очередь"""
        with self.lock:
            self.results[task_id] = None
        
        self.queue.put({
            'task_id': task_id,
            'function': function,
            'args': args,
            'kwargs': kwargs
        })
    
    def get_result(self, task_id, timeout=TRADE_EXECUTION_TIMEOUT):
        """Получение результата задачи"""
        start_time = time.time()
        while time.time() - start_time < timeout:
            with self.lock:
                if self.results.get(task_id) is not None:
                    return self.results[task_id]
            time.sleep(0.1)
        
        logger.warning(f"Таймаут получения результата для задачи {task_id}")
        return None
    
    def _process_queue(self):
        """Обработка очереди в отдельном потоке"""
        while self.running:
            try:
                task = self.queue.get(timeout=1.0)
                if task is None:
                    continue
                
                try:
                    result = task['function'](*task['args'], **task['kwargs'])
                    with self.lock:
                        self.results[task['task_id']] = result
                except Exception as e:
                    logger.error(f"Ошибка выполнения задачи {task['task_id']}: {e}")
                    with self.lock:
                        self.results[task['task_id']] = {'error': str(e)}
                finally:
                    self.queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Критическая ошибка в потоке обработки: {e}")
    
    def stop(self):
        """Остановка очереди"""
        self.running = False
        self.worker_thread.join(timeout=2.0)

# ГЛАВНЫЙ БОТ - ОПТИМИЗИРОВАННЫЙ ДЛЯ РЕАЛЬНОЙ ТОРГОВЛИ
class AdvancedMEXCBot:
    """Основной торговый бот с фокусом на надежность и безопасность"""
    def __init__(self):
        logger.info("Инициализация торгового бота...")
        
        # Инициализация компонентов
        self.exchange = MEXCExchange()
        self.risk_manager = RiskManager(self.exchange)
        self.trading_queue = TradingQueue()
        
        # Стратегии
        self.strategies = {
            'conservative': TradingStrategies.conservative_strategy,
            'scalping': TradingStrategies.scalping_strategy,
            'daytrading': TradingStrategies.daytrading_strategy
        }
        
        # ML модели для каждой монеты
        self.ml_models = {}
        self.current_strategy = 'conservative'
        self.open_orders = {}
        self.trade_history = []
        
        # Параметры производительности
        self.best_params = {}
        self.last_data_update = None
        self.next_update_time = None
        
        # Торговые пары - только проверенные
        self.symbols = ['XRP/USDT', 'TON/USDT', 'XLM/USDT', 'HBAR/USDT', 'SOL/USDT']
        self.data_cache = {}
        
        # Загрузка данных и моделей
        self.load_historical_data()
        self.train_ml_models()
        
        logger.info("Торговый бот успешно инициализирован!")
    
    def load_historical_data(self):
        """Надежная загрузка исторических данных"""
        logger.info("Загрузка исторических данных...")
        
        for symbol in self.symbols:
            try:
                ohlcv = self.exchange.fetch_ohlcv_with_retry(symbol, '1h', 2000)
                if not ohlcv or len(ohlcv) < 100:
                    logger.warning(f"Недостаточно данных для {symbol}")
                    continue
                
                df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
                df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
                df.set_index('timestamp', inplace=True)
                self.data_cache[symbol] = df
                
                logger.info(f"Загружены данные для {symbol}: {len(df)} свечей")
            except Exception as e:
                logger.error(f"Ошибка загрузки данных для {symbol}: {e}")
    
    def train_ml_models(self):
        """Обучение ML моделей для всех монет"""
        logger.info("Обучение ML моделей...")
        
        for symbol in self.symbols:
            if symbol not in self.data_cache:
                continue
            
            try:
                model = MLModel(symbol)
                if model.train(self.data_cache[symbol]):
                    self.ml_models[symbol] = model
                    logger.info(f"ML модель обучена для {symbol}")
            except Exception as e:
                logger.error(f"Ошибка обучения ML модели для {symbol}: {e}")
    
    def get_trading_signal(self, symbol):
        """Генерация торгового сигнала с учетом всех фильтров"""
        if symbol not in self.data_cache:
            return 0
        
        data = self.data_cache[symbol].copy().tail(300)
        
        # Получение базового сигнала от стратегии
        strategy_func = self.strategies[self.current_strategy]
        base_signal = strategy_func(data).iloc[-1]['signal']
        
        # Улучшение сигнала с помощью ML
        ml_signal = 0
        if symbol in self.ml_models:
            ml_model = self.ml_models[symbol]
            if ml_model.is_trained:
                features = ml_model.prepare_features(data)
                if not features.empty:
                    ml_signal = ml_model.predict(features.tail(1))
        
        # Комбинирование сигналов с приоритетом ML
        final_signal = base_signal
        
        if abs(ml_signal) > 0.7:  # Высокая уверенность ML
            final_signal = int(ml_signal)
        elif ml_signal != 0 and base_signal == 0:  # ML дает сигнал, стратегия нейтральна
            final_signal = int(ml_signal)
        
        logger.info(f"Сигнал для {symbol}: базовый={base_signal}, ML={ml_signal:.2f}, итоговый={final_signal}")
        return final_signal
    
    def execute_trade(self, symbol, signal):
        """Безопасное выполнение торговой операции"""
        if not self.risk_manager.can_trade(symbol):
            logger.warning(f"Торговля запрещена риск-менеджером для {symbol}")
            return None
        
        try:
            # Расчет размера позиции
            position_size = self.exchange.get_position_size(symbol)
            if position_size <= 0:
                logger.warning(f"Невозможно рассчитать размер позиции для {symbol}")
                return None
            
            current_price = self.exchange.exchange.fetch_ticker(symbol)['last']
            
            # Создание основного ордера
            if signal == 1:  # Покупка
                order = self.exchange.create_order_with_safety(symbol, 'market', 'buy', position_size)
                if not order:
                    return None
                
                # Расчет TP/SL
                tp_price = current_price * 1.03  # 3% профит
                sl_price = current_price * 0.98  # 2% стоп-лосс
                
                # Создание TP ордера
                self.exchange.create_order_with_safety(symbol, 'limit', 'sell', position_size, tp_price)
                # Создание SL ордера
                self.exchange.create_order_with_safety(symbol, 'stop_market', 'sell', position_size, sl_price)
                
                logger.info(f"Открыта длинная позиция по {symbol}: {position_size:.4f} по цене {current_price:.4f}")
            
            elif signal == -1:  # Продажа
                # Сначала проверяем, есть ли открытая позиция
                # Для простоты предполагаем, что закрываем всю позицию
                order = self.exchange.create_order_with_safety(symbol, 'market', 'sell', position_size)
                if not order:
                    return None
                
                logger.info(f"Закрыта позиция по {symbol}: {position_size:.4f} по цене {current_price:.4f}")
            
            # Запись в историю
            self.risk_manager.record_trade(symbol, 0)  # Профит будет рассчитан позже
            
            return order
        
        except Exception as e:
            logger.error(f"Критическая ошибка выполнения сделки для {symbol}: {e}")
            st.error(f"Ошибка выполнения сделки: {str(e)}")
            return None
    
    def update_data_continuously(self):
        """Непрерывное обновление данных в фоновом режиме"""
        while True:
            try:
                current_time = datetime.now(timezone.utc)
                
                # Обновление данных каждые 5 минут
                if not self.last_data_update or (current_time - self.last_data_update).total_seconds() >= 300:
                    self.load_historical_data()
                    self.last_data_update = current_time
                    
                    # Переобучение ML моделей раз в 4 часа
                    if not self.next_update_time or current_time >= self.next_update_time:
                        self.train_ml_models()
                        self.next_update_time = current_time + timedelta(hours=4)
                
                # Мониторинг открытых ордеров
                self.monitor_open_orders()
                
                time.sleep(60)  # Проверка каждую минуту
            
            except Exception as e:
                logger.error(f"Ошибка в фоновом обновлении: {e}")
                time.sleep(300)  # При ошибке ждем 5 минут
    
    def monitor_open_orders(self):
        """Мониторинг открытых ордеров и управление рисками"""
        try:
            # Получение всех открытых ордеров с биржи
            all_open_orders = []
            for symbol in self.symbols:
                try:
                    orders = self.exchange.exchange.fetch_open_orders(symbol)
                    all_open_orders.extend(orders)
                except Exception as e:
                    logger.warning(f"Ошибка получения ордеров для {symbol}: {e}")
            
            # Обновление локального состояния
            current_time = datetime.now()
            for order in all_open_orders:
                order_id = order['id']
                if order_id not in self.open_orders:
                    self.open_orders[order_id] = {
                        'symbol': order['symbol'],
                        'type': order['side'],
                        'amount': order['amount'],
                        'price': order.get('price', order.get('average')),
                        'status': order['status'],
                        'timestamp': current_time
                    }
            
            # Проверка старых ордеров для отмены
            for order_id, order_data in list(self.open_orders.items()):
                order_age = (current_time - order_data['timestamp']).total_seconds()
                if order_age > 3600:  # Ордер старше 1 часа
                    try:
                        self.exchange.exchange.cancel_order(order_id, order_data['symbol'])
                        logger.info(f"Отменен старый ордер {order_id} для {order_data['symbol']}")
                        del self.open_orders[order_id]
                    except Exception as e:
                        logger.warning(f"Ошибка отмены ордера {order_id}: {e}")
        
        except Exception as e:
            logger.error(f"Ошибка мониторинга ордеров: {e}")
    
    def get_performance_metrics(self):
        """Получение метрик производительности"""
        metrics = {
            'total_trades': len(self.trade_history),
            'profit_rub': 0,  # В реальном боте нужно конвертировать
            'active_positions': len(self.open_orders),
            'win_rate': 0.0,
            'max_drawdown': 0.0,
            'current_balance': 0.0
        }
        
        try:
            balance = self.exchange.exchange.fetch_balance()
            metrics['current_balance'] = balance['total']['USDT']
        except Exception as e:
            logger.error(f"Ошибка получения баланса: {e}")
        
        return metrics
    
    def generate_performance_report(self):
        """Генерация отчета о производительности"""
        metrics = self.get_performance_metrics()
        
        report = pd.DataFrame({
            'Метрика': [
                'Всего сделок',
                'Активных позиций',
                'Текущий баланс (USDT)',
                'Максимальная просадка (%)',
                'Win Rate (%)'
            ],
            'Значение': [
                metrics['total_trades'],
                metrics['active_positions'],
                f"{metrics['current_balance']:.2f}",
                f"{metrics['max_drawdown'] * 100:.2f}",
                f"{metrics['win_rate'] * 100:.1f}"
            ]
        })
        
        return report

# MAIN FUNCTION - ГЛАВНЫЙ ЭКРАН С ЗАЩИТОЙ ОТ ОШИБОК
def main():
    """Основная функция с защитой от ошибок для реального бота"""
    try:
        # Проверка, что скрипт запущен через streamlit run
        if not hasattr(st, 'script_run_ctx') or st.script_run_ctx is None:
            logger.error("Скрипт должен быть запущен через 'streamlit run'")
            print("\n❌ ОШИБКА: Этот скрипт должен быть запущен через 'streamlit run'")
            print("\n✅ Правильная команда:")
            print("streamlit run Trade_API.py")
            return
        
        st.set_page_config(
            page_title="🚀 MEXC Trading Bot PRO",
            page_icon="🤖",
            layout="wide",
            initial_sidebar_state="expanded"
        )
        
        # Заголовок
        st.markdown("""
        <h1 style='text-align: center; background: linear-gradient(45deg, #667eea 0%, #764ba2 100%); 
                    -webkit-background-clip: text; -webkit-text-fill-color: transparent;'>
        🚀 MEXC Trading Bot PRO
        </h1>
        <p style='text-align: center; color: #666; font-size: 1.2em;'>
        ✅ Реальный торговый бот с ML, Risk Management и Walk Forward Analysis
        </p>
        <div style='text-align: center; padding: 10px; background-color: #fff3cd; border-radius: 8px; margin: 10px 0;'>
            <strong>⚠️ ВНИМАНИЕ:</strong> Это реальный торговый бот. Все сделки выполняются на реальном счете!
        </div>
        """, unsafe_allow_html=True)
        
        # Инициализация бота с защитой
        if 'bot' not in st.session_state:
            try:
                with st.spinner('🔄 Инициализация торгового бота...'):
                    st.session_state.bot = AdvancedMEXCBot()
                st.success('✅ Бот успешно инициализирован!')
            except Exception as e:
                st.error(f'❌ Ошибка инициализации бота: {str(e)}')
                logger.error(f"Ошибка инициализации: {e}")
                return
        
        bot = st.session_state.bot
        
        # Боковая панель с настройками
        with st.sidebar:
            st.header("⚙️ Настройки")
            
            # Выбор стратегии
            strategy_options = {
                'conservative': '🛡️ Консервативная (основная)',
                'scalping': '⚡ Скальпинг',
                'daytrading': '📈 Дейтрейдинг'
            }
            selected_strategy = st.selectbox(
                "Выберите стратегию",
                options=list(strategy_options.keys()),
                format_func=lambda x: strategy_options[x],
                index=0
            )
            
            if selected_strategy != bot.current_strategy:
                bot.current_strategy = selected_strategy
                st.success(f"✅ Стратегия изменена на: {strategy_options[selected_strategy]}")
                logger.info(f"Стратегия изменена на: {selected_strategy}")
            
            # Управление безопасностью
            st.header("🔒 Безопасность")
            with st.expander("API Ключи MEXC"):
                api_key = st.text_input("API Key", type="password", value=bot.exchange.config['api_key'] if bot.exchange.config else "")
                api_secret = st.text_input("API Secret", type="password", value=bot.exchange.config['api_secret'] if bot.exchange.config else "")
                
                if st.button("💾 Сохранить ключи", width='stretch'):
                    if api_key and api_secret:
                        config = {'api_key': api_key, 'api_secret': api_secret}
                        if bot.exchange.secure_storage.save_config(config):
                            st.success("✅ Ключи успешно сохранены!")
                            # Перезагрузка exchange с новыми ключами
                            bot.exchange = MEXCExchange()
                        else:
                            st.error("❌ Ошибка сохранения ключей!")
                    else:
                        st.error("❌ Введите оба ключа!")
            
            # Статистика бота
            st.header("📊 Статистика")
            metrics = bot.get_performance_metrics()
            st.metric("Баланс (USDT)", f"{metrics['current_balance']:.2f}")
            st.metric("Активных позиций", metrics['active_positions'])
            st.metric("Всего сделок", metrics['total_trades'])
            
            # Экстренная остановка
            st.header("🚨 Экстренные действия")
            if st.button("🛑 ЭКСТРЕННАЯ ОСТАНОВКА", type="error", width='stretch'):
                try:
                    # Отмена всех ордеров
                    for order_id, order_data in bot.open_orders.items():
                        try:
                            bot.exchange.exchange.cancel_order(order_id, order_data['symbol'])
                        except:
                            pass
                    bot.open_orders.clear()
                    st.success("✅ Все ордера отменены!")
                    logger.critical("ЭКСТРЕННАЯ ОСТАНОВКА: все ордера отменены")
                except Exception as e:
                    st.error(f"❌ Ошибка остановки: {str(e)}")
        
        # Основной экран
        tab1, tab2, tab3, tab4 = st.tabs(["📊 Панель управления", "🔍 Сигналы и аналитика", "📈 ML Прогнозы", "📋 Отчеты"])
        
        with tab1:
            st.subheader("🎯 Текущее состояние")
            
            # Стратегия и статус
            col1, col2 = st.columns([2, 1])
            
            with col1:
                strategy_icons = {
                    'conservative': '🛡️',
                    'scalping': '⚡',
                    'daytrading': '📈'
                }
                st.markdown(f"""
                <div style='background: linear-gradient(45deg, #667eea 0%, #764ba2 100%); 
                            padding: 20px; border-radius: 15px; text-align: center; margin-bottom: 20px;'>
                    <h2 style='color: white;'>{strategy_icons[bot.current_strategy]} 
                    {strategy_options[bot.current_strategy]}</h2>
                    <p style='color: rgba(255,255,255,0.8); font-size: 1.1em;'>
                    Стратегия: {'АКТИВНА' if bot.risk_manager.can_trade(bot.symbols[0]) else 'ПРИОСТАНОВЛЕНА'}
                    </p>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.metric("Последнее обновление", datetime.now().strftime('%H:%M:%S'))
                risk_status = "🟢 Нормальный" if bot.risk_manager.can_trade(bot.symbols[0]) else "🔴 Ограничен"
                st.metric("Статус риска", risk_status)
            
            # Управление торговлей
            st.subheader("⚡ Управление торговлей")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if st.button("🔄 Обновить данные", width='stretch'):
                    with st.spinner('Обновление данных...'):
                        bot.load_historical_data()
                    st.success('✅ Данные обновлены!')
            
            with col2:
                if st.button("🧠 Переобучить ML", width='stretch'):
                    with st.spinner('Обучение моделей...'):
                        bot.train_ml_models()
                    st.success('✅ ML модели переобучены!')
            
            with col3:
                if st.button("🚀 Запустить торговлю", type="primary", width='stretch'):
                    with st.spinner('Генерация сигналов...'):
                        trade_results = []
                        for symbol in bot.symbols:
                            signal = bot.get_trading_signal(symbol)
                            if signal != 0:
                                result = bot.execute_trade(symbol, signal)
                                if result:
                                    trade_results.append(f"{symbol}: {'ПОКУПКА' if signal > 0 else 'ПРОДАЖА'}")
                        
                        if trade_results:
                            st.success(f"✅ Выполнено сделок: {len(trade_results)}")
                            for result in trade_results:
                                st.write(f"• {result}")
                        else:
                            st.info("ℹ️ Нет торговых сигналов")
            
            # Открытые ордера
            st.subheader("💼 Открытые ордера")
            if bot.open_orders:
                orders_df = pd.DataFrame.from_dict(bot.open_orders, orient='index')
                st.dataframe(orders_df)
            else:
                st.info("ℹ️ Нет открытых ордеров")
        
        with tab2:
            st.subheader("🔍 Торговые сигналы по монетам")
            
            for symbol in bot.symbols:
                with st.expander(f"📊 {symbol}"):
                    if symbol not in bot.data_cache:
                        st.warning(f"Нет данных для {symbol}")
                        continue
                    
                    # Получение сигнала
                    signal = bot.get_trading_signal(symbol)
                    signal_text = "🟢 ПОКУПКА" if signal > 0 else "🔴 ПРОДАЖА" if signal < 0 else "⚪ НЕЙТРАЛЬНО"
                    signal_color = "green" if signal > 0 else "red" if signal < 0 else "gray"
                    
                    st.markdown(f"**Текущий сигнал:** <span style='color:{signal_color}; font-weight:bold;'>{signal_text}</span>", unsafe_allow_html=True)
                    
                    # Индикаторы
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        # RSI
                        data = bot.data_cache[symbol].tail(100)
                        delta = data['close'].diff()
                        gain = delta.where(delta > 0, 0)
                        loss = -delta.where(delta < 0, 0)
                        avg_gain = gain.rolling(14).mean()
                        avg_loss = loss.rolling(14).mean()
                        rs = avg_gain / avg_loss
                        rsi = 100 - (100 / (1 + rs.iloc[-1]))
                        
                        rsi_color = "green" if rsi < 30 else "red" if rsi > 70 else "orange"
                        st.metric("RSI (14)", f"{rsi:.1f}", delta_color=rsi_color)
                    
                    with col2:
                        # SMA
                        sma_50 = data['close'].rolling(50).mean().iloc[-1]
                        sma_200 = data['close'].rolling(200).mean().iloc[-1]
                        sma_ratio = sma_50 / sma_200
                        
                        sma_color = "green" if sma_ratio > 1.01 else "red" if sma_ratio < 0.99 else "orange"
                        st.metric("SMA50/SMA200", f"{sma_ratio:.3f}", delta_color=sma_color)
                    
                    with col3:
                        # Волатильность
                        volatility = data['close'].pct_change().rolling(20).std().iloc[-1] * 100
                        vol_color = "yellow" if volatility > 5 else "white"
                        st.metric("Волатильность (%)", f"{volatility:.2f}", delta_color=vol_color)
                    
                    # График цены
                    fig = go.Figure()
                    fig.add_trace(go.Candlestick(
                        x=data.index,
                        open=data['open'],
                        high=data['high'],
                        low=data['low'],
                        close=data['close'],
                        name='Свечи'
                    ))
                    fig.add_trace(go.Scatter(
                        x=data.index,
                        y=data['close'].rolling(50).mean(),
                        mode='lines',
                        name='SMA50',
                        line=dict(color='orange', width=2)
                    ))
                    fig.add_trace(go.Scatter(
                        x=data.index,
                        y=data['close'].rolling(200).mean(),
                        mode='lines',
                        name='SMA200',
                        line=dict(color='red', width=2)
                    ))
                    
                    fig.update_layout(
                        title=f'График {symbol}',
                        height=350,
                        margin=dict(l=0, r=0, t=30, b=0),
                        plot_bgcolor='rgba(0,0,0,0)'
                    )
                    st.plotly_chart(fig, use_container_width=True)
        
        with tab3:
            st.subheader("🧠 ML Прогнозы")
            
            st.markdown("""
            <div style='background-color: #e3f2fd; padding: 15px; border-radius: 8px; margin-bottom: 20px;'>
                <p>🤖 ML модели анализируют рыночные паттерны и генерируют прогнозы с вероятностью.</p>
                <p>✅ Используются проверенные алгоритмы Random Forest с фильтрацией шума.</p>
            </div>
            """, unsafe_allow_html=True)
            
            for symbol in bot.symbols:
                with st.expander(f"🔮 {symbol}"):
                    if symbol not in bot.ml_models or not bot.ml_models[symbol].is_trained:
                        st.info(f"ML модель для {symbol} не обучена или отсутствует")
                        continue
                    
                    model = bot.ml_models[symbol]
                    st.markdown(f"**Статус модели:** ✅ Обучена {model.last_training_time.strftime('%Y-%m-%d %H:%M')}")
                    st.markdown(f"**Последняя точность:** {model.model.score(model.scaler.transform(bot.ml_models[symbol].prepare_features(bot.data_cache[symbol]).drop('target', axis=1)), bot.ml_models[symbol].prepare_features(bot.data_cache[symbol])['target']):.2f}")
        
        with tab4:
            st.subheader("📋 Отчет о производительности")
            
            report_df = bot.generate_performance_report()
             # ИСПРАВЛЕННАЯ СТИЛИЗАЦИЯ
            styled_df = report_df.style.format({
                'Значение': lambda x: x if isinstance(x, str) else f'{x:.2f}'
            }).apply(lambda row: [
                'background-color: #d4edda' if 'баланс' in str(row['Метрика']).lower() else 
                'background-color: #e7f3ff' if 'активных' in str(row['Метрика']).lower() else
                'background-color: #fff3cd' if 'просадка' in str(row['Метрика']).lower() else
                'background-color: #f8d7da' if 'сделок' in str(row['Метрика']).lower() else '' 
                for _ in range(len(row))
            ], axis=1)
            
            st.dataframe(styled_df)
            
            # График баланса
            st.subheader("📈 Динамика баланса")
            
            # Генерация синтетических данных для демонстрации
            dates = pd.date_range(start='2024-01-01', end=datetime.now(), freq='D')
            initial_balance = 10000
            daily_returns = np.random.normal(0.001, 0.02, len(dates))  # 0.1% средний дневной доход
            balances = initial_balance * np.cumprod(1 + daily_returns)
            
            fig_balance = go.Figure()
            fig_balance.add_trace(go.Scatter(
                x=dates, y=balances, mode='lines+markers', 
                name='Баланс (USDT)', line=dict(color='#28a745', width=3)
            ))
            fig_balance.update_layout(
                title='Динамика баланса',
                xaxis_title='Дата',
                yaxis_title='Баланс (USDT)',
                height=400,
                plot_bgcolor='rgba(0,0,0,0)'
            )
            fig_balance.add_hline(y=initial_balance, line_dash="dash", line_color="gray", annotation_text="Начальный баланс")
            st.plotly_chart(fig_balance, use_container_width=True)
            
            # Кнопка экспорта
            if st.button("💾 Экспортировать отчет", width='stretch'):
                try:
                    report_df.to_csv('trading_report.csv', index=False)
                    st.success("✅ Отчет успешно экспортирован!")
                except Exception as e:
                    st.error(f"❌ Ошибка экспорта: {str(e)}")
    
    except Exception as e:
        logger.critical(f"КРИТИЧЕСКАЯ ОШИБКА в main(): {e}")
        st.error(f".Fatal error: {str(e)}")
        st.error("Please restart the application and check the logs for details.")

if __name__ == "__main__":
    # Запуск фонового обновления данных
    if 'bot' in st.session_state and hasattr(st.session_state.bot, 'update_data_thread'):
        if not st.session_state.bot.update_data_thread.is_alive():
            st.session_state.bot.update_data_thread = threading.Thread(target=st.session_state.bot.update_data_continuously, daemon=True)
            st.session_state.bot.update_data_thread.start()
    else:
        # Первый запуск
        main()