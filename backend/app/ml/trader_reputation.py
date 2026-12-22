"""
TraderReputation - maintains and evaluates historical trader behaviour.
Each flag raises the reputation score by 10 (max 60) and stores a history snapshot.
"""


class TraderReputation:
    MAX_SCORE = 60.0
    STEP = 10.0

    def get_reputation(self, conn, trader_id):
        cur = conn.cursor()
        cur.execute("SELECT reputation_score FROM trader_reputation WHERE trader_id = %s", (trader_id,))
        row = cur.fetchone()
        return row[0] if row else 0.0

    def max_reputation(self, conn, trader_ids):
        return max([self.get_reputation(conn, t) for t in trader_ids], default=0.0)

    def update_reputation(self, conn, trader_ids, alert_timestamp):
        cur = conn.cursor()
        for tid in trader_ids:
            current = self.get_reputation(conn, tid)
            new_score = min(self.MAX_SCORE, current + self.STEP) if current else self.STEP
            cur.execute("SELECT trader_id, flag_count FROM trader_reputation WHERE trader_id = %s", (tid,))
            exists = cur.fetchone()
            if exists:
                new_flag_count = exists[1] + 1
                cur.execute("UPDATE trader_reputation SET flag_count = flag_count + 1, last_flagged = %s, reputation_score = %s WHERE trader_id = %s",
                            (alert_timestamp, new_score, tid))
            else:
                new_flag_count = 1
                cur.execute("INSERT INTO trader_reputation (trader_id, flag_count, last_flagged, reputation_score) VALUES (%s, 1, %s, %s)",
                            (tid, alert_timestamp, new_score))
            try:
                cur.execute("INSERT INTO trader_reputation_history (trader_id, reputation_score, flag_count) VALUES (%s,%s,%s)",
                            (tid, new_score, new_flag_count))
            except Exception as e:
                print(f"[trader_reputation_history] failed to record: {e}")


trader_reputation = TraderReputation()