; Run with z3 election_bounds.smt2. Both counterexample queries must be unsat.
(set-logic QF_BV)
(define-sort Word () (_ BitVec 32))
(define-fun zero () Word #x00000000)
(define-fun one () Word #x00000001)
(define-fun mask ((lo Word) (hi Word) (word Word)) Word
  (let ((base (bvshl word #x00000005))
        (span (bvadd (bvsub hi lo) one)))
    (let ((delta (bvsub lo base)))
      (let ((shift (ite (bvslt delta zero) zero (ite (bvsgt delta #x0000001f) #x0000001f delta))))
        (let ((room (bvsub #x00000020 shift)))
          (let ((n (ite (bvslt span room) span room)))
            (ite (or (bvult word (bvlshr lo #x00000005)) (bvugt word (bvlshr hi #x00000005)))
                 zero
                 (ite (= n #x00000020) #xffffffff
                      (bvshl (bvsub (bvshl one (bvand n #x0000001f)) one) shift)))))))))
(declare-const outerLo Word)
(declare-const innerLo Word)
(declare-const innerHi Word)
(declare-const outerHi Word)
(declare-const word Word)
(declare-const own Word)
(declare-const peers Word)
; Nonempty nested intervals. All signed arithmetic used to construct the
; mask must be representable. The largest admitted span is INT_MAX.
(assert (bvule outerLo innerLo))
(assert (bvule innerLo innerHi))
(assert (bvule innerHi outerHi))
(assert (bvule outerHi #x7fffffff))
(assert (bvult (bvsub outerHi outerLo) #x7fffffff))
(push)
; Search for a bit lost by growing the interval.
(assert (distinct (bvand (mask innerLo innerHi word) (bvnot (mask outerLo outerHi word))) zero))
(check-sat)
(pop)
; An eligible lane contributes its own word. Peers cannot change the bits
; surviving that lane's own-word gate when both extreme masks agree on them.
(declare-const waveLo Word)
(declare-const waveHi Word)
(assert (bvule outerLo waveLo))
(assert (bvule waveLo innerLo))
(assert (bvule innerHi waveHi))
(assert (bvule waveHi outerHi))
(assert (= (bvand own (mask innerLo innerHi word)) (bvand own (mask outerLo outerHi word))))
(assert (distinct (bvand own (bvor peers own) (mask waveLo waveHi word))
                  (bvand own (mask innerLo innerHi word))))
(check-sat)
