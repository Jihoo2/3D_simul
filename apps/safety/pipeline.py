"""앞 단계를 별도 스레드에서 미리 해 두기 (RESULTS 54). 순서는 바뀌지 않으므로 판단 결과도 같다.
영상 읽기 → 관절 검출 → 판단·그리기 → 보내기를 동시에 돌리면, 한 장에 걸리는 시간이 '합'이 아니라 '가장 느린 단계'가 된다."""
import threading
from queue import Full, Queue

AHEAD = 2   # 미리 만들어 두는 최대 장수. 크면 화면이 그만큼 늦어진다


def put(box, closed, item):
    """받는 쪽이 멈출 때까지 자리가 나기를 기다려 넣는다."""
    while not closed.is_set():
        try:
            return box.put(item, timeout=0.1)
        except Full:
            continue


def fill(items, box, closed):
    try:
        for item in items:
            put(box, closed, ("item", item))
            if closed.is_set():
                break
        put(box, closed, ("end", None))
    except Exception as e:                       # 오류도 받는 쪽으로 넘겨 앱의 오류 처리를 그대로 탄다
        put(box, closed, ("error", e))
    finally:
        items.close()


def ahead(items):
    """제너레이터 items를 별도 스레드에서 돌리고 같은 순서로 내놓는다."""
    box, closed = Queue(AHEAD), threading.Event()
    threading.Thread(target=fill, args=(items, box, closed), daemon=True).start()
    try:
        while True:
            kind, value = box.get()
            if kind == "error":
                raise value
            if kind == "end":
                return
            yield value
    finally:
        closed.set()
