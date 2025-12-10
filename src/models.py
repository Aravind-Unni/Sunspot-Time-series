from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, LSTM, GRU, Dense, Dropout

def build_model(model_type, input_shape):
    model = Sequential()
    
    layer_map = {
        'SimpleRNN': SimpleRNN,
        'LSTM': LSTM,
        'GRU': GRU
    }
    
    if model_type not in layer_map:
        raise ValueError(f"Model type {model_type} not supported.")
        
    LayerClass = layer_map[model_type]
    
    # Layer 1
    model.add(LayerClass(units=50, activation='tanh', return_sequences=True, input_shape=input_shape))
    model.add(Dropout(0.2))
    
    # Layer 2
    model.add(LayerClass(units=50, activation='tanh', return_sequences=True))
    model.add(Dropout(0.2))
    
    # Layer 3
    model.add(LayerClass(units=50, activation='tanh', return_sequences=True))
    model.add(Dropout(0.2))
    
    # Layer 4
    model.add(LayerClass(units=50, activation='tanh'))
    model.add(Dropout(0.2))
    
    # Output Layer
    model.add(Dense(units=1))
    
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model