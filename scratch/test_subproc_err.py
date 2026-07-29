import multiprocessing
from multiprocessing.shared_memory import SharedMemory


def test_proc(shm_name):
    print("Child process started")
    try:
        shm = SharedMemory(name=shm_name)
        print("Child shm attached successfully")
        print(f"Child shared-memory size: {len(shm.buf)} bytes")
        import cv2

        print("cv2 imported in child")
        cap = cv2.VideoCapture(0)  # or dummy
        print("cap created in child")
        cap.release()
        shm.close()
        print("Child finished normally")
    except Exception:
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    shm_name = "test_shm_123"
    try:
        shm = SharedMemory(name=shm_name, create=True, size=1000)
        p = multiprocessing.Process(target=test_proc, args=(shm_name,))
        p.start()
        p.join()
        shm.close()
        shm.unlink()
        print("Main finished")
    except Exception:
        import traceback

        traceback.print_exc()
