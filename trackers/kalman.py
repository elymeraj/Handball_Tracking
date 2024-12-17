
import numpy as np

class KalmanFilter:
    def __init__(self):
        """
        initialise le filtre de Kalman pour
        """
        self.dt = 1.0  #intervale de temps entre deux mesures
        self.state = np.zeros((6, 1))  # etat [x, y, vx, vy, ax, ay]
        self.covariance = np.eye(6) * 1000  # la matrice de covariance initiale

        #matrice de transition d'etat
        self.F = np.array([
            [1, 0, self.dt, 0, 0.5 * self.dt**2, 0],
            [0, 1, 0, self.dt, 0, 0.5 * self.dt**2],
            [0, 0, 1, 0, self.dt, 0],
            [0, 0, 0, 1, 0, self.dt],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1]])

        #matrice d'observation
        self.H = np.array([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0]])

        #bruit de mesure et processus
        self.R = np.eye(2) * 0.5  
        self.Q = np.eye(6) * 0.01  

    def predict(self):
        """
        prédit l'état futur 
        """
        self.state = np.dot(self.F, self.state)
        self.covariance = np.dot(self.F, np.dot(self.covariance, self.F.T)) + self.Q
        # Retourne x, y
        return self.state[:2]  

    def update(self, measurement):
        """
        met à jour l'etat en fonction de la mesure
        Args:
            measurement (tuple):coordonnées observées (x, y)
        """
        measurement = np.array(measurement).reshape(2, 1)
        y = measurement - np.dot(self.H, self.state)
        S = np.dot(self.H, np.dot(self.covariance, self.H.T)) + self.R
        K = np.dot(np.dot(self.covariance, self.H.T), np.linalg.inv(S))
        self.state += np.dot(K, y)
        I = np.eye(self.F.shape[0])
        self.covariance = np.dot(I - np.dot(K, self.H), self.covariance)
        return self.state[:2]  
