"""Job de prueba: imprime progreso (para validar cola, SSE y cancelacion)."""
import time

for i in range(1, 6):
    print(f"progreso {i}/5", flush=True)
    time.sleep(0.3)
print("fin", flush=True)
