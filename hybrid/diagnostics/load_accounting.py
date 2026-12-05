"""Clock and request-accounting checks for load tests, independent of SQL."""
class ClockCheck:
    def __init__(self,wall,mono,tolerance=2.):
        self.wall=wall;self.mono=mono;self.tolerance=tolerance;self.max_gap=0.

    def sample(self,wall,mono):
        gap=(wall-self.wall)-(mono-self.mono)
        self.max_gap=max(self.max_gap,abs(gap))
        return abs(gap)<=self.tolerance


def accounting(planned,submitted,success,errors,rejected):
    if submitted!=success+errors or submitted+rejected>planned:
        raise ValueError('Lost or duplicated load requests')
    return {'planned':planned,'submitted':submitted,'successful':success,'sql_errors':errors,
            'rejected':rejected,'unsent':planned-submitted-rejected,
            'failure_fraction_of_attempted':(errors+rejected)/(submitted+rejected) if submitted+rejected else None}
