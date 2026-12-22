from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def make_scaled_lr():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter = 5000))
    
    
    
def make_gb():
    return GradientBoostingClassifier(random_state=42)