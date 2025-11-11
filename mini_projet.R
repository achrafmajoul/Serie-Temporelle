# Charger les packages nécessaires
library(quantmod)
library(zoo)
library(rugarch)
library(ggplot2)
library(Ecdat)
library(forecast)
library(fpp2)
library(fpp3)
library(tseries)
library(vars)
library(dynlm)

# Télécharger les données META depuis Yahoo Finance
meta <- getSymbols("META", src = "yahoo", from = "2005-01-01", to = "2025-01-01", auto.assign = FALSE)

# Utiliser la colonne "Adjusted Close" et supprimer les NA
closedAdj <- zoo(na.omit(meta[, 6]))

# Conversion en série temporelle
ts_meta <- ts(as.numeric(closedAdj), start = c(2005, 1), frequency = 252)
plot(ts_meta)

#Décomposition de la série
decomposed <- decompose(ts_meta)
plot(decomposed)

# Tester la stationnarité des séries temporelles

adf_test <- adf.test(ts_meta, alternative = "stationary")
print(adf_test)

# Différencier la série
data_diff <- diff(ts_meta)


# Refaire le test ADF sur la série différenciée
adf_test_diff <- adf.test(data_diff, alternative = "stationary")
print(adf_test_diff)

# Visualiser l'ACF et la PACF avec un nombre spécifique de lags entiers
par(mfrow = c(1, 2))  

# Limiter les lags à 10
acf(data_diff, lag.max = 10, main = "ACF de la série différenciée")
pacf(data_diff, lag.max = 10, main = "PACF de la série différenciée")

# Moyenne mobile simple sur 30 jours
mb_model <- zoo::rollmean(ts_meta, k = 30, fill = NA)

# Résumé du modèle
summary(mb_model)

# Visualisation
plot(ts_meta, main = "Série Temporelle avec Moyenne Mobile", col = "blue")
lines(mb_model, col = "orange", lwd = 2)

# Création de l'indice temporel
time_index <- 1:length(ts_meta)

# Ajuster un modèle de régression linéaire
linear_model <- lm(ts_meta ~ time_index)

# Résumé du modèle
summary(linear_model)

# Ajouter les prédictions au graphique
plot(ts_meta, main = "Série Temporelle avec Tendance Linéaire", col = "blue")
lines(time_index, predict(linear_model), col = "red", lwd = 2)


# Ajuster le modèle ARIMA(4, 0, 4)
arima_model <- arima(data_diff, order = c(4, 0, 4))

# Résumé du modèle ARIMA
summary(arima_model)

# Calculer les résidus du modèle
residuals_arima <- residuals(arima_model)

# Graphique des résidus
plot(residuals_arima, main = "Graphique des résidus du modèle ARIMA")


# Test de Ljung-Box
Box.test(residuals_arima, lag = 10, type = "Ljung-Box")

# 1. Diviser les données en train et test
train_size <- floor(0.9 * length(data_diff)) 
train_data <- data_diff[1:train_size]
test_data <- data_diff[(train_size + 1):length(data_diff)]

# 2. Ajuster le modèle ARIMA sur les données d'entraînement
model_arima_train <- arima(train_data, order = c(4, 0, 4))


# 3. Faire des prédictions sur l'ensemble de test
forecast_arima <- forecast(model_arima_train, h = length(test_data))

# Visualiser les prévisions
plot(forecast_arima, main = "Prédictions ARIMA sur les données de test")

# 4. Calculer les erreurs de prévision
forecast_values <- forecast_arima$mean  
actual_values <- test_data  

# Calculer MAE (Mean Absolute Error)
mae <- mean(abs(forecast_values - actual_values))

# Calculer RMSE (Root Mean Squared Error)
rmse <- sqrt(mean((forecast_values - actual_values)^2))

# Afficher les résultats
cat("MAE:", mae, "\n")
cat("RMSE:", rmse, "\n")

auto_model <- auto.arima(data_diff)
summary(auto_model)

# Spécifier un modèle ARCH(1) avec une distribution normale
spec <- ugarchspec(
  variance.model = list(model = "sGARCH", garchOrder = c(1, 0)), 
  mean.model = list(armaOrder = c(0, 0)),  
  distribution.model = "norm"  
)

# Ajuster le modèle ARCH(1)
arch_fit <- ugarchfit(spec, data_diff)

# Afficher un résumé du modèle ajusté
show(arch_fit)

# Graphique des résidus
plot(residuals(arch_fit), main = "Graphique des résidus du modèle ARCH")

# Test Ljung-Box sur les résidus
Box.test(residuals(arch_fit), lag = 20, type = "Ljung-Box")


# Spécifier un modèle GARCH(1, 1)
garch_spec <- ugarchspec(
  mean.model = list(armaOrder = c(0, 0), include.mean = TRUE),
  variance.model = list(model = "sGARCH", garchOrder = c(1, 1)), 
  distribution.model = "norm" 
)

# Ajuster le modèle GARCH aux données
garch_fit <- ugarchfit(spec = garch_spec, data = data_diff)

# Résumé du modèle ajusté
show(garch_fit)

# Graphique des résidus
plot(residuals(garch_fit), main = "Graphique des résidus du modèle GARCH")

# Test Ljung-Box sur les résidus
Box.test(residuals(garch_fit), lag = 20, type = "Ljung-Box")
