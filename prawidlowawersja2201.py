import sys
import pandas as pd
import csv
import numpy as np
from datetime import datetime
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from PyQt5.QtCore import Qt
from PyQt5 import QtWidgets, QtGui, QtCore
from PyQt5.QtWidgets import QVBoxLayout, QTableWidget, QTableWidgetItem,  QListWidget, QComboBox, QLabel, QLineEdit, QHBoxLayout, QPushButton, QApplication, QMainWindow, QWidget,  QMessageBox
from PyQt5.QtWebEngineWidgets import QWebEngineView
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

def load_data_for_model():
    matches = []
    with open("C:/Users/kacpe/Desktop/projekt informatyk/results.csv", newline='', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            # Parsowanie daty
            date = datetime.strptime(row['date'], '%Y-%m-%d')
            year = date.year
            home_team = row['home_team']
            away_team = row['away_team']
            home_score = int(row['home_score'])
            away_score = int(row['away_score'])

            # Określenie wyniku meczu: 1 - wygrana gospodarza, 0 - remis, -1 - przegrana gospodarza
            if home_score > away_score:
                result = 1  # Wygrana gospodarza
            elif home_score < away_score:
                result = -1  # Wygrana gościa
            else:
                result = 0  # Remis
            matches.append([home_team, away_team, year, result])
    return matches

    # Stworzenie modelu regresji logistycznej z OneVsRestClassifier
def create_logistic_regression_model(matches):
    # Przygotowanie danych wejściowych
    teams = set([match[0] for match in matches] + [match[1] for match in matches])
    le_home = LabelEncoder()
    le_away = LabelEncoder()
    le_home.fit(list(teams))
    le_away.fit(list(teams))

    X = []
    y = []

    for match in matches:
        home_team, away_team, year, result = match
        X.append([le_home.transform([home_team])[0], le_away.transform([away_team])[0], year])
        y.append(result)

    X = np.array(X)
    y = np.array(y)

    # Podział na zbiór uczący i testowy
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Stworzenie modelu regresji logistycznej z OneVsRestClassifier
    logistic_regression = LogisticRegression(max_iter=1000, solver='lbfgs')
    model = OneVsRestClassifier(logistic_regression)

    # Wytrenowanie modelu
    model.fit(X_train, y_train)

    return model, le_home, le_away

def filter_matches_for_teams(matches, team_1, team_2):
    filtered_matches = []

    for match in matches:
        home_team, away_team, year, result = match
        
        # Sprawdzamy oba przypadki:
        if {home_team, away_team} == {team_1, team_2}:  # Bez względu na kolejność
            if home_team == team_1 and away_team == team_2:
                # Drużyna 1 jako gospodarz, drużyna 2 jako gość
                filtered_matches.append((home_team, away_team, year, result))
            elif home_team == team_2 and away_team == team_1:
                # Drużyna 1 jako gość, drużyna 2 jako gospodarz - odwracamy wynik
                filtered_matches.append((away_team, home_team, year, -result))

    return filtered_matches

# Wczytanie danych
dk = pd.read_csv("C:/Users/kacpe/Desktop/projekt informatyk/scorers1.csv")

dk = dk.dropna(subset=['Liczba Goli', 'Najczęstszy Przedział'])

# Inicjalizacja KMeans z domyślną liczbą klastrów
default_clusters = 50
km = KMeans(n_clusters=default_clusters)
dk['Cluster'] = km.fit_predict(dk[['Liczba Goli', 'Najczęstszy Przedział']])
class TableWindow(QtWidgets.QWidget):
    def __init__(self, file_path):
        super().__init__()
        # Wczytanie danych z pliku C SV
        try:
            self.df = pd.read_csv(file_path)  # Wczytanie danych
        except Exception as e:
            print(f"Nie udało się wczytać pliku: {e}")
            self.df = pd.DataFrame() 

        self.original_df = self.df.copy()

        # Tworzymy widget centralny
        central_widget = QWidget(self)
        layout = QVBoxLayout()

        # Dodajemy ComboBox do wyboru klastra
        self.cluster_selector = QComboBox(self)
        self.cluster_selector.currentIndexChanged.connect(self.display_cluster_data)  # Po zmianie indeksu wybieramy inny klaster
        layout.addWidget(QLabel("Wybierz klaster:"))
        layout.addWidget(self.cluster_selector)

        # Tworzymy pole do wpisywania tekstu
        self.search_box = QLineEdit(self)
        self.search_box.setPlaceholderText("Wpisz słowo do filtrowania...")
        self.search_box.textChanged.connect(self.filter_table)  # Po każdej zmianie w tekście wywołaj funkcję filtrowania
        layout.addWidget(self.search_box)

        # Tworzymy tabelę
        self.table = QTableWidget()
        layout.addWidget(self.table)

        # Funkcja do ustawienia danych w tabeli
        self.set_table_data(self.df)

        # Kolumny, dla których chcemy mieć przyciski sortowania
        sortable_columns = ["date", "minute"]  # Tutaj wybieramy tylko te kolumny

        # Tworzymy przyciski do sortowania tylko dla wybranych kolumn
        button_layout = QHBoxLayout()
        for col in sortable_columns:
            # Tworzymy przyciski do sortowania rosnąco i malejąco
            sort_asc_button = QPushButton(f"Sortuj {col} ↑")
            sort_desc_button = QPushButton(f"Sortuj {col} ↓")
            
            # Przypisujemy funkcję do sortowania przy kliknięciu tylko dla tych kolumn
            sort_asc_button.clicked.connect(lambda checked, col=col: self.sort_column(col, True))
            sort_desc_button.clicked.connect(lambda checked, col=col: self.sort_column(col, False))
            
            button_layout.addWidget(sort_asc_button)
            button_layout.addWidget(sort_desc_button)

        layout.addLayout(button_layout)
        central_widget.setLayout(layout)

        # Przeprowadzamy K-means na wybranych cechach
        self.apply_kmeans()

        self.setLayout(layout)
    def classify_half(self, minute):
        """Funkcja do klasyfikowania minuty na połowy"""
        if minute <= 45:
            return True
        else:
            return False

    def set_table_data(self, data):
        """Ustawia dane w tabeli (ukrywamy kolumny 'half' i 'cluster')"""
        # Usuwamy kolumny 'half' i 'cluster' z wyświetlania
        data_to_display = data.drop(columns=['half', 'cluster'], errors='ignore')

        self.table.setRowCount(data_to_display.shape[0])
        self.table.setColumnCount(data_to_display.shape[1])

        # Ustawiamy nagłówki kolumn
        self.table.setHorizontalHeaderLabels(data_to_display.columns)

        # Wypełniamy tabelę danymi
        for row in range(data_to_display.shape[0]):
            for col in range(data_to_display.shape[1]):
                self.table.setItem(row, col, QTableWidgetItem(str(data_to_display.iloc[row, col])))

    def sort_column(self, column_name, ascending=True):
        """Sortowanie wierszy po wybranej kolumnie w obrębie klastra"""
        # Pobieramy wybrany klaster
        selected_cluster = self.cluster_selector.currentIndex() - 1

        # Wybieramy dane z wybranego klastra
        cluster_data = self.df[self.df['cluster'] == selected_cluster]

        # Filtrowanie danych na podstawie tekstu w wyszukiwarce
        search_text = self.search_box.text()
        if search_text:
            cluster_data = cluster_data[cluster_data.apply(lambda row: row.astype(str).str.contains(search_text).any(), axis=1)]

        # Sortowanie przefiltrowanych danych
        sorted_cluster_data = cluster_data.sort_values(by=column_name, ascending=ascending)

        # Ustawiamy tabelę z posortowanymi danymi dla wybranego klastra
        self.set_table_data(sorted_cluster_data)

    def filter_table(self):
        """Funkcja do filtrowania tabeli na podstawie tekstu wpisanego w QLineEdit"""
        search_text = self.search_box.text()  # Pobieramy tekst, który użytkownik wpisał, i zamieniamy na małe litery
        
        if not search_text:
            self.set_table_data(self.df)
            return
        # Filtrowanie danych
        filtered_df = self.df[self.df.apply(lambda row: row.astype(str).str.contains(search_text).any(), axis=1)]

        # Aktualizowanie tabeli z przefiltrowanymi danymi
        self.set_table_data(filtered_df)

    def apply_kmeans(self):
        """Zastosowanie algorytmu K-means do danych"""
        # Klasyfikowanie minut na połowy
        self.df['half'] = self.df['minute'].apply(self.classify_half)

        # Wybieramy cechy, które będą używane do klastrowania
        features = self.df[['half', 'own_goal', 'penalty']]  # Możemy dodać inne cechy według potrzeby

        # Skalujemy dane, aby były w tej samej skali (wymagane przez K-means)
        scaler = StandardScaler()
        scaled_features = scaler.fit_transform(features)

        # Zastosowanie K-means z 4 klastrami
        kmeans = KMeans(n_clusters=4, random_state=42)
        self.df['cluster'] = kmeans.fit_predict(scaled_features)

        # Ustawiamy ComboBox z numerami klastrów oraz "Brak"
        clusters = ['Brak', '2połowa', '1połowa', 'karny', 'samobój']
        self.cluster_selector.clear()
        self.cluster_selector.addItems(clusters)

        # Ustawiamy domyślnie "Brak"
        self.cluster_selector.setCurrentIndex(0)

        # Wyświetlamy dane z pierwszego klastra jako domyślne
        self.display_cluster_data()

    def display_cluster_data(self):
        selected_cluster_index = self.cluster_selector.currentIndex()

        if selected_cluster_index == 0:  # Jeśli wybrano "Brak", nie filtrujemy po klastrze
            cluster_data = self.df
        else:
            # Wybieramy dane z wybranego klastra
            selected_cluster = selected_cluster_index - 1  # Bo "Brak" ma indeks 0
            cluster_data = self.df[self.df['cluster'] == selected_cluster]

        # Filtrujemy dane na podstawie tekstu w wyszukiwarce
        search_text = self.search_box.text()
        if search_text:
            cluster_data = cluster_data[cluster_data.apply(lambda row: row.astype(str).str.contains(search_text).any(), axis=1)]

        # Ustawiamy tabelę, aby wyświetlała dane (bez kolumny 'half' i 'cluster')
        self.set_table_data(cluster_data)



class FootballPredictorApp(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Football Predictor: Analiza Wyników i Prognozy Meczów")
        self.setGeometry(100, 100, 1200, 800)

        self.central_widget = QtWidgets.QStackedWidget()
        self.setCentralWidget(self.central_widget)
     # Załaduj dane i stwórz model
        matches = load_data_for_model()
        self.matches = matches  # Zapisujemy wszystkie mecze
        self.model, self.le_home, self.le_away = create_logistic_regression_model(matches)

        self.teams = sorted(set(self.le_home.classes_))  # Wczytanie drużyn
        self.filtered_teams_1 = self.teams
        self.filtered_teams_2 = self.teams
        # Tworzenie stron 
        self.statistics_widget = self.create_statistics_page()
        self.h2h_widget = self.create_h2h_page()
        self.kmeans_widget = self.create_kmeans_page()
        self.prob_widget = self.create_probability_page()
        self.home_widget = self.create_home_page()

        # Dodanie stron 
        self.central_widget.addWidget(self.home_widget)
        self.central_widget.addWidget(self.statistics_widget)
        self.central_widget.addWidget(self.kmeans_widget)
        self.central_widget.addWidget(self.h2h_widget)
        self.central_widget.addWidget(self.prob_widget)

    def create_home_page(self):
        home_widget = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout()

        # Tytul
        title_label = QtWidgets.QLabel("Football Predictor: Analiza Wyników i Prognozy Meczów")
        title_label.setFont(QtGui.QFont("Arial", 24, QtGui.QFont.Bold))
        title_label.setAlignment(QtCore.Qt.AlignCenter)
        layout.addWidget(title_label)

        # Przycisk
        buttons_layout = QtWidgets.QHBoxLayout()
        for page_widget, name in [
            (self.statistics_widget, "Statystyki"),
            (self.kmeans_widget, "Klastrowanie"),
            (self.h2h_widget, "H2H"),
            (self.prob_widget, "Prawdopodobieństwo"),
        ]:
            button = QtWidgets.QPushButton(name)
            button.clicked.connect(lambda _, p=page_widget: self.central_widget.setCurrentWidget(p))
            buttons_layout.addWidget(button)

        layout.addLayout(buttons_layout)
        home_widget.setLayout(layout)
        return home_widget

    def create_statistics_page(self):
        stats_widget = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout()

        # Przycisk powrot
        back_button = QtWidgets.QPushButton("Powrót")
        back_button.clicked.connect(lambda: self.central_widget.setCurrentWidget(self.home_widget))
        back_button.setFixedWidth(100)
        layout.addWidget(back_button, alignment=QtCore.Qt.AlignLeft)

        # Tytul
        title_label = QtWidgets.QLabel("Statystyki")
        title_label.setFont(QtGui.QFont("Arial", 20, QtGui.QFont.Bold))
        title_label.setAlignment(QtCore.Qt.AlignCenter)
        layout.addWidget(title_label)

        # Wczytanie danych do tabeli
        file_path = "C:/Users/kacpe/Desktop/projekt informatyk/goalscorersedited.csv"
        table_window = TableWindow(file_path)  # Zainicjowanie okna z tabelą
        layout.addWidget(table_window)

        stats_widget.setLayout(layout)
        return stats_widget
    def create_kmeans_page(self):
        kmeans_widget = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout()
         # Przycisk powrot
        back_button = QtWidgets.QPushButton("Powrót")
        back_button.clicked.connect(lambda: self.central_widget.setCurrentWidget(self.home_widget))
        back_button.setFixedWidth(100)
        layout.addWidget(back_button, alignment=QtCore.Qt.AlignLeft)

        # Tytul
        title_label = QtWidgets.QLabel("Klastrowanie")
        title_label.setFont(QtGui.QFont("Arial", 20, QtGui.QFont.Bold))
        title_label.setAlignment(QtCore.Qt.AlignCenter)
        layout.addWidget(title_label)

        
        # Etykieta
        self.label = QLabel("Wprowadź nazwisko piłkarza:")
        layout.addWidget(self.label)

        # Pole tekstowe do wpisania nazwiska piłkarza
        self.player_input = QLineEdit()
        layout.addWidget(self.player_input)

        # Lista do sugerowania piłkarzy
        self.suggest_list = QListWidget(self)
        self.suggest_list.setVisible(False)
        layout.addWidget(self.suggest_list)

        # Pole do wprowadzania liczby klastrów
        self.cluster_input_label = QLabel("Wprowadź liczbę klastrów (1 - 2500):")
        layout.addWidget(self.cluster_input_label)

        self.cluster_input = QLineEdit(str(default_clusters))
        layout.addWidget(self.cluster_input)

        # Przycisk do zaktualizowania liczby klastrów
        self.update_button = QPushButton("Zaktualizuj Klastry")
        self.update_button.clicked.connect(self.update_clusters)
        layout.addWidget(self.update_button)

        # Tabela do wyświetlania wyników
        self.table = QTableWidget()
        self.table.setColumnCount(4)
        for col in range(self.table.columnCount()):
            self.table.setColumnWidth(col, 200)
        self.table.setHorizontalHeaderLabels(['Piłkarz', 'Liczba Goli', 'Najczęstszy Przedział', 'Gole w Najczęstszym Przedziale'])
        layout.addWidget(self.table)

        # Etykieta na statystyki wybranego piłkarza
        self.player_stats_label = QLabel("")
        layout.addWidget(self.player_stats_label)

        self.player_input.textChanged.connect(self.update_suggestion_list)
        self.suggest_list.itemClicked.connect(self.on_suggest_item_clicked)
        kmeans_widget.setLayout(layout)
        return kmeans_widget
    def update_clusters(self):
        """Aktualizuje liczbę klastrów na podstawie wprowadzonej wartości."""
        try:
            clusters = int(self.cluster_input.text())
            if 1 <= clusters <= 2500:
                # Ponowne przeprowadzenie klasteryzacji z nową liczbą klastrów
                km = KMeans(n_clusters=clusters)
                dk['Cluster'] = km.fit_predict(dk[['Liczba Goli', 'Najczęstszy Przedział']])
                self.show_message(f"Liczba klastrów została zaktualizowana do {clusters}")
            else:
                self.show_error("Liczba klastrów musi być w przedziale 1 - 2500")
        except ValueError:
            self.show_error("Proszę podać prawidłową liczbę całkowitą")

    def show_message(self, message):
     #   Wyświetla komunikat o sukcesie.
        self.player_stats_label.setText(message)

    def show_error(self, message):
    #    Wyświetla komunikat o błędzie za pomocą QMessageBox.
        msg = QMessageBox()
        msg.setIcon(QMessageBox.Critical)
        msg.setWindowTitle("Błąd")
        msg.setText(message)
        msg.setStandardButtons(QMessageBox.Ok)
        msg.exec_()

    def update_suggestion_list(self):
     #  Aktualizuje listę sugerowanych piłkarzy na podstawie wprowadzonego tekstu.
        search_text = self.player_input.text().lower()
        if search_text:
            matching_players = dk[dk['Piłkarz'].str.lower().str.contains(search_text)]
            player_names = matching_players['Piłkarz'].unique().tolist()
            self.suggest_list.clear()
            self.suggest_list.addItems(player_names)
            self.suggest_list.setVisible(True)
        else:
            self.suggest_list.setVisible(False)

    def on_suggest_item_clicked(self, item):
     #   Po kliknięciu na piłkarza wyświetl jego statystyki i podobnych piłkarzy.
        player_name = item.text()
        self.display_similar_players(player_name)

    def display_similar_players(self, player_name):
       #Wyświetla podobnych piłkarzy na podstawie wybranego piłkarza.
        # Sprawdzenie, czy piłkarz istnieje
        player = dk[dk['Piłkarz'].str.contains(player_name, case=False, na=False)]  # Dopasowanie do fragmentu

        if player.empty:
            self.show_error("Piłkarz nie znaleziony!")
            return
        
        # Wyświetlanie statystyk wybranego piłkarza
        player_goals = player['Liczba Goli'].values[0]
        player_interval = player['Najczęstszy Przedział'].values[0]
        player_goals_in_interval = player['Gole w Najczęstszym Przedziale'].values[0]  # Nowa kolumna z golami w przedziale
        
        # Zamiana przedziału czasowego na zakres (np. 46 -> 46-50)
        player_interval_str = self.format_interval(player_interval)

        self.player_stats_label.setText(f"Statystyki piłkarza: {player_name}\nLiczba Goli: {player_goals}\nNajczęstszy Przedział: {player_interval_str}\nGole w przedziale: {player_goals_in_interval}")

        # Znalezienie klastru piłkarza
        player_cluster = player['Cluster'].values[0]

        # Wyszukanie piłkarzy z tego samego klastra (bez aktualnego piłkarza)
        similar_players = dk[dk['Cluster'] == player_cluster]
        similar_players = similar_players[similar_players['Piłkarz'] != player_name]

        # Wyszukiwanie 5 najbardziej podobnych piłkarzy
        similar_players_list = similar_players[['Piłkarz', 'Liczba Goli', 'Najczęstszy Przedział', 'Gole w Najczęstszym Przedziale']].head(5)

        # Czyszczenie tabeli
        self.table.setRowCount(0)

        # Wypełnienie tabeli wynikami
        for index, row in similar_players_list.iterrows():
            row_position = self.table.rowCount()
            self.table.insertRow(row_position)
            self.table.setItem(row_position, 0, QTableWidgetItem(row['Piłkarz']))
            self.table.setItem(row_position, 1, QTableWidgetItem(str(row['Liczba Goli'])))

            # Zamiana przedziału na zakres w tabeli
            interval_str = self.format_interval(row['Najczęstszy Przedział'])
            self.table.setItem(row_position, 2, QTableWidgetItem(interval_str))

            # Wyświetlanie goli w przedziale
            self.table.setItem(row_position, 3, QTableWidgetItem(str(row['Gole w Najczęstszym Przedziale'])))

        # Dopasowanie szerokości kolumn do zawartości
        self.table.resizeColumnsToContents()

    def format_interval(self, interval):
     #Formatuje przedział czasowy do postaci 'xx-xx'.
        start_interval = int(interval)
        end_interval = start_interval + 4  # 5-minutowy przedział
        return f"{start_interval}-{end_interval}"    
    def create_h2h_page(self):
        h2h_widget = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout()

        # przycisk powrot
        back_button = QtWidgets.QPushButton("Powrót")
        back_button.clicked.connect(lambda: self.central_widget.setCurrentWidget(self.home_widget))
        back_button.setFixedWidth(100)
        layout.addWidget(back_button, alignment=QtCore.Qt.AlignLeft)

        # tytul
        title_label = QtWidgets.QLabel("H2H")
        title_label.setFont(QtGui.QFont("Arial", 20, QtGui.QFont.Bold))
        title_label.setAlignment(QtCore.Qt.AlignCenter)
        layout.addWidget(title_label)
        
        input_layout = QtWidgets.QHBoxLayout()
        team1_input = QtWidgets.QLineEdit()
        team1_input.setPlaceholderText("Drużyna 1")
        team2_input = QtWidgets.QLineEdit()
        team2_input.setPlaceholderText("Drużyna 2")
        input_layout.addWidget(team1_input)
        input_layout.addWidget(team2_input)
        layout.addLayout(input_layout)

        # przycisk porownaj
        compare_button = QtWidgets.QPushButton("Porównaj")
        compare_button.setFixedWidth(100)
        layout.addWidget(compare_button, alignment=QtCore.Qt.AlignCenter)

         # Dodajemy wykres
        self.figure = plt.figure(figsize=(10, 5))
        self.canvas = FigureCanvas(self.figure)
        layout.addWidget(self.canvas)

        compare_button.clicked.connect(lambda: self.compare_teams(team1_input.text(), team2_input.text()))
        h2h_widget.setLayout(layout)
        return h2h_widget
    
    def compare_teams(self, team1_name, team2_name):

        file_path = "C:/Users/kacpe/Desktop/projekt informatyk/results.csv"

        # Wczytujemy dane
        df = pd.read_csv(file_path, usecols=['home_team', 'away_team', 'home_score', 'away_score'])
        
        # Filtrujemy wyniki na podstawie drużyn
        result_home_team = df[df['home_team'] == team1_name]
        result_away_team = df[df['away_team'] == team2_name]
        
        overall_goals_homex = result_home_team[result_home_team['home_team'] == team1_name]['home_score'].sum()
        overall_goals_awayx = result_away_team[result_away_team['away_team'] == team1_name]['away_score'].sum()
        total_goalsx = overall_goals_homex + overall_goals_awayx

        overall_goals_homez = result_home_team[result_home_team['home_team'] == team2_name]['home_score'].sum()
        overall_goals_awayz = result_away_team[result_away_team['away_team'] == team2_name]['away_score'].sum()
        total_goalsz = overall_goals_homez + overall_goals_awayz
#################################################################################
        # Zliczamy wyniki
        home_goals = result_home_team[result_home_team['away_team'] == team2_name]['home_score'].sum()
        away_goals = result_away_team[result_away_team['home_team'] == team1_name]['away_score'].sum()
        x = int(home_goals)
        y = int(away_goals)
         # Obliczanie bilansu zwycięstw, remisów, porażek
        wins_team1 = 0
        wins_team2 = 0
        draws = 0

        for _, row in df.iterrows():
            if (row['home_team'] == team1_name and row['away_team'] == team2_name) or (row['home_team'] == team2_name and row['away_team'] == team1_name):
                if row['home_score'] > row['away_score']:
                    if row['home_team'] == team1_name:
                        wins_team1 += 1
                    else:
                        wins_team2 += 1
                elif row['home_score'] < row['away_score']:
                    if row['away_team'] == team1_name:
                        wins_team1 += 1
                    else:
                        wins_team2 += 1
                else:
                    draws += 1

             # Rysowanie wykresu poziomego
        self.figure.clear()
        ax1 = self.figure.add_subplot(131)
        bars1 = ax1.barh([team1_name, team2_name], [x, y], color=['blue', 'red'])
        # Dodajemy etykiety liczby bramek przy słupkach wykresu 1
        for bar in bars1:
            width = bar.get_width()  # Wysokość słupka
            ax1.text(width + 0.1, bar.get_y() + bar.get_height() / 2, str(width), va='center', fontsize=12)
        # Etykiety
        ax1.set_xlabel('Liczba bramek')
        ax1.set_title('Bramki drużyn w meczach między sobą')

        ax2 = self.figure.add_subplot(132)  # Drugi wykres (całkowite bramki)
        bars2 = ax2.barh([team1_name, team2_name], [total_goalsx, total_goalsz], color=['cyan', 'pink'])
        ax2.set_xlabel('Całkowite bramki')
        ax2.set_title('Całkowita ilość bramek drużyn')
        for bar in bars2:
            width = bar.get_width()  # Wysokość słupka
            ax2.text(width + 0.1, bar.get_y() + bar.get_height() / 2, str(width), va='center', fontsize=12)
    # Wykres 3: Bilans zwycięstw, remisów, porażek
        ax3 = self.figure.add_subplot(133)
        bars3 = ax3.barh([team1_name, 'Draw', team2_name], [wins_team1, draws, wins_team2], color=['green', 'yellow', 'purple'])
        ax3.set_xlabel('Bilans')
        ax3.set_title('Bilans meczów drużyn')
        for bar in bars3:
            width = bar.get_width()  # Wysokość słupka
            ax3.text(width + 0.1, bar.get_y() + bar.get_height() / 2, str(width), va='center', fontsize=12)
        # Odświeżenie wykresu
        self.canvas.draw()
  
    def create_probability_page(self):
        prob_widget = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout()

        # przycisk powrot
        back_button = QtWidgets.QPushButton("Powrót")
        back_button.clicked.connect(lambda: self.central_widget.setCurrentWidget(self.home_widget))
        back_button.setFixedWidth(100)
        layout.addWidget(back_button, alignment=QtCore.Qt.AlignLeft)

        # tytul
        title_label = QtWidgets.QLabel("Prawdopodobieństwo")
        title_label.setFont(QtGui.QFont("Arial", 20, QtGui.QFont.Bold))
        title_label.setAlignment(QtCore.Qt.AlignCenter)
        layout.addWidget(title_label)

        self.team_search_1 = QLineEdit(self)
        self.team_search_1.setPlaceholderText("Wyszukaj drużynę 1 (gospodarz)")
        self.team_search_1.textChanged.connect(self.filter_teams_1)
        layout.addWidget(self.team_search_1)

        self.team_list_1 = QListWidget(self)
        self.team_list_1.itemClicked.connect(self.select_team_1)  # Po kliknięciu na drużynę w liście
        layout.addWidget(self.team_list_1)

        self.team_search_2 = QLineEdit(self)
        self.team_search_2.setPlaceholderText("Wyszukaj drużynę 2 (gość)")
        self.team_search_2.textChanged.connect(self.filter_teams_2)
        layout.addWidget(self.team_search_2)

        self.team_list_2 = QListWidget(self)
        self.team_list_2.itemClicked.connect(self.select_team_2)  # Po kliknięciu na drużynę w liście
        layout.addWidget(self.team_list_2)

        # Dodanie QLabel do wyświetlania wybranych drużyn
        self.result_label = QLabel("Wybierz drużyny", self)
        layout.addWidget(self.result_label)

        self.probability_label = QLabel("", self)
        layout.addWidget(self.probability_label)

        self.update_team_list(self.team_list_1, self.filtered_teams_1)
        self.update_team_list(self.team_list_2, self.filtered_teams_2)

        prob_widget.setLayout(layout)
        return prob_widget
    def filter_teams_1(self):
        query = self.team_search_1.text().lower()
        self.filtered_teams_1 = [team for team in self.teams if query in team.lower()]
        self.update_team_list(self.team_list_1, self.filtered_teams_1)

    def filter_teams_2(self):
        query = self.team_search_2.text().lower()
        self.filtered_teams_2 = [team for team in self.teams if query in team.lower()]
        self.update_team_list(self.team_list_2, self.filtered_teams_2)

    def update_team_list(self, list_widget, teams):
        list_widget.clear()
        list_widget.addItems(teams)

    def select_team_1(self, item):
        self.team_search_1.setText(item.text())  # Ustawienie wybranej drużyny w polu tekstowym
        self.update_result_label()

    def select_team_2(self, item):
        self.team_search_2.setText(item.text())  # Ustawienie wybranej drużyny w polu tekstowym
        self.update_result_label()

    def update_result_label(self):
        team_1 = self.team_search_1.text().strip()
        team_2 = self.team_search_2.text().strip()

        if team_1 and team_2:
            self.result_label.setText(f"Wybrane drużyny: {team_1} vs {team_2}")
            self.calculate_probabilities(team_1, team_2)
        else:
            self.result_label.setText("Wybierz obie drużyny.")

    def calculate_probabilities(self, team_1, team_2):
        # Filtrowanie meczów tylko dla wybranych drużyn
        filtered_matches = filter_matches_for_teams(self.matches, team_1, team_2)

        if not filtered_matches:
            self.probability_label.setText("Brak meczów między tymi drużynami.")
            return

        # Przygotowanie danych tylko dla tych meczów
        X_filtered = []
        y_filtered = []

        for match in filtered_matches:
            home_team, away_team, year, result = match
            X_filtered.append([self.le_home.transform([home_team])[0], self.le_away.transform([away_team])[0], year])
            y_filtered.append(result)

        X_filtered = np.array(X_filtered)
        y_filtered = np.array(y_filtered)
        
        # Sprawdzamy, czy mamy tylko jedną klasę w wynikach
        if len(set(y_filtered)) == 1:
            self.probability_label.setText("Brak wystarczającej różnorodności wyników dla tego zestawu meczów.")
            return

        # Tworzymy nowy model regresji logistycznej na podstawie przefiltrowanych danych
        logistic_regression = LogisticRegression(max_iter=1000, solver='lbfgs')
        model = OneVsRestClassifier(logistic_regression)

        # Wytrenowanie modelu na przefiltrowanych danych
        model.fit(X_filtered, y_filtered)

        # Obliczanie prawdopodobieństw
        year = datetime.now().year  # Używamy bieżącego roku jako przykładowego roku meczu
        team_1_encoded = self.le_home.transform([team_1])[0]
        team_2_encoded = self.le_away.transform([team_2])[0]

        # Przewidywanie wyniku dla wybranych drużyn
        probabilities = model.predict_proba([[team_1_encoded, team_2_encoded, year]])

        # W zależności od liczby klas, obliczamy wyniki
        if len(probabilities[0]) == 3:
            draw_prob = probabilities[0][1]  # Wygrana gospodarza
            lose_prob = probabilities[0][0]  # Remis
            win_prob = probabilities[0][2]  # Przegrana gospodarza

            # Określenie, która drużyna ma wyższe prawdopodobieństwo na wygraną
            if win_prob > lose_prob:
                win_team = team_1
                lose_team = team_2
                # Wyświetlanie prawdopodobieństw z odpowiednim przypisaniem do drużyn
                self.probability_label.setText(f"Prawdopodobieństwa:\n"
                                               f"Wygrana {win_team}: {win_prob*100:.2f}%\n"
                                               f"Remis: {draw_prob*100:.2f}%\n"
                                               f"Przegrana {win_team}: {lose_prob*100:.2f}%")
            else:
                win_team = team_2
                lose_team = team_1
                # Wyświetlanie prawdopodobieństw z odpowiednim przypisaniem do drużyn
                self.probability_label.setText(f"Prawdopodobieństwa:\n"
                                               f"Wygrana {lose_team}: {win_prob*100:.2f}%\n"
                                               f"Remis: {draw_prob*100:.2f}%\n"
                                               f"Przegrana {lose_team}: {lose_prob*100:.2f}%")

        elif len(probabilities[0]) == 2:
            win_prob = probabilities[0][1]  # Wygrana gospodarza
            draw_prob = probabilities[0][0]  # Remis

            if win_prob >= draw_prob:
                self.probability_label.setText(f"Prawdopodobieństwa:\n"
                                               f"Wygrana {team_1}: {win_prob*100:.2f}%\n"
                                               f"Remis: {draw_prob*100:.2f}%")
            else:
                self.probability_label.setText(f"Prawdopodobieństwa:\n"
                                               f"Remis: {win_prob*100:.2f}%\n"
                                               f"Przegrana {team_1}: {draw_prob*100:.2f}%")
                                               
                
        else:
            self.probability_label.setText("Błąd w obliczeniach prawdopodobieństwa.")



if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    main_app = FootballPredictorApp()
    main_app.show()
    sys.exit(app.exec_())
