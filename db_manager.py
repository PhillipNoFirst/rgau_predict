import os
import logging
import pyodbc
import pandas as pd

# --- НАСТРОЙКИ ПОДКЛЮЧЕНИЯ К SQL SERVER ---
SERVER_NAME = 'DESKTOP-Q81GNLD\\SQLEXPRESS'
DATABASE_NAME = 'database_football'

CONNECTION_STRING = (
    f"DRIVER={{ODBC Driver 17 for SQL Server}};"
    f"SERVER={SERVER_NAME};"
    f"DATABASE={DATABASE_NAME};"
    f"Trusted_Connection=yes;"  # Windows Authentication (без пароля)
    f"TrustServerCertificate=yes;"  # Отключаем проверку SSL для локальной БД
)

# --- ПУТИ К РЕЗЕРВНЫМ ФАЙЛАМ ---
# Предполагаем, что этот файл лежит в корне проекта, рядом с папкой data
DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
GAMES_FILE = os.path.join(DATA_DIR, 'games_clean1.csv')
TEAMS_FILE = os.path.join(DATA_DIR, 'chempionaty_vyshaya_liga_komandy_dodelany_2.xlsx')


def get_connection():
    """Создает и возвращает подключение к БД SQL Server."""
    return pyodbc.connect(CONNECTION_STRING, timeout=3)


def check_connection() -> bool:
    """Быстрая проверка, доступна ли база данных (с таймаутом, чтобы не вешать Flask)."""
    try:
        conn = get_connection()
        conn.close()
        return True
    except Exception as e:
        logging.warning(f"БД недоступна: {e}")
        return False


def fetch_data_as_df(query: str, params: tuple = None) -> pd.DataFrame:
    """Выполняет SELECT запрос к БД и возвращает pandas DataFrame."""
    conn = get_connection()
    try:
        if params:
            return pd.read_sql(query, conn, params=params)
        return pd.read_sql(query, conn)
    finally:
        conn.close()


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Главная функция загрузки данных.
    Пытается взять из SQL Server. Если не выходит — берет из CSV/Excel.
    Возвращает кортеж: (games_df, teams_df)
    """

    # 1. ПЫТАЕМСЯ ВЗЯТЬ ИЗ БАЗЫ ДАННЫХ
    if check_connection():
        print("✅ Подключение к SQL Server успешно. Загружаем из БД...")
        try:
            games_df = fetch_data_as_df("SELECT * FROM games")

            # Запрос для склейки команд и университетов
            query_teams = """
                            SELECT 
                                t.id_team, 
                                u.name_university AS team_name 
                            FROM teams t
                            JOIN university u ON t.id_university = u.id_university
                        """
            # ВОТ ЭТУ СТРОКУ НУЖНО БЫЛО ДОБАВИТЬ (выполняем запрос)
            teams_df = fetch_data_as_df(query_teams)
            games_df = games_df.rename(columns={'home_id': 'home_team', 'away_id': 'away_team'})

            # Если таблицы не пустые — возвращаем их
            if not games_df.empty and not teams_df.empty:
                print(f"📊 Данные загружены из БД: games ({len(games_df)} строк), teams ({len(teams_df)} строк).")
                return games_df, teams_df
            else:
                print("⚠️ Таблицы в БД пусты. Переключаемся на файлы.")

        except Exception as e:
            print(f"❌ Ошибка чтения таблиц из БД: {e}. Переключаемся на файлы.")

    # 2. РЕЗЕРВНЫЙ ВАРИАНТ (ЧТЕНИЕ ФАЙЛОВ)
    print("📁 Загрузка данных из локальных файлов (CSV/Excel)...")

    # Проверяем, существуют ли файлы
    if not os.path.exists(GAMES_FILE) or not os.path.exists(TEAMS_FILE):
        raise FileNotFoundError("Не найдены ни база данных, ни локальные файлы с данными! Проверьте папку data.")

    # Читаем файлы
    games_df = pd.read_csv(GAMES_FILE)
    teams_df = pd.read_excel(TEAMS_FILE, sheet_name='teams')  # добавил sheet_name на всякий случай, как было у вас

    print(f"📊 Данные загружены из файлов: games ({len(games_df)} строк), teams ({len(teams_df)} строк).")
    return games_df, teams_df