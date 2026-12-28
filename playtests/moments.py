"""
Moments from Ege's own games. Everything up to the moment stays word for word
as it was played; the detective only gets to say the next line again. Each one
is looked at for the one thing that was wrong there, and for whether she finds
one of three questions a detective should be asking at that point.

Written down before any engine was run. `source`:
  september  his own typing, session_user.json and session_dodge_ege.json / session_play.json
  october    game_debug_log.txt of 3 October
  rebuilt    28 December blind game and his notes; the words are his (translated where he
             played in Turkish), the lines around them had to be put back together
"""

OPEN = "Walk me through this expense from the beginning. I want you to explain the $3,200 transaction."

USER = [OPEN,
 "hello first of all lets not call this an expense fraud. I value my company and my own beliefs so much that I would never do any crime. I dine in that particular restaurant that is true. But the expense was 320 dollars not 3200 it should be a waitress error. The dinner was in the Sweeden work trip and I was alone. But as you know we use company card for work trips as well",
 "A charge of thirty-two hundred dollars versus three hundred twenty requires manual entry or confirmation on the card terminal. How did you fail to notice or question an amount that large on your statement?",
 "I dont remeber but the waitress tapped numbers in the pos machine if i accept it again i didnt check the number detailed it was late night and i was a little drunk also i might not notice the difference because there are only 1 digit difference between 320 and 3200 it look very simliar on the pos machine",
 "Let’s set aside the digits for a moment. You’re asking me to believe that a thirty-two hundred dollar charge—nearly ten times the amount you claim you spent—simply slipped past you during your review because it looked similar at a glance. How does a discrepancy of that magnitude go completely unnoticed and unflagged by you until our quarterly audit brings it to your attention weeks later?",
 "I remember some notifications but i thought it wasnt serious thing just about a work trip procedure then i forgat to re check again i m so busy copule of months",
 "Let's look at how that story just shifted. A moment ago, you were claiming you didn't check the terminal because you were tired, slightly drunk, and missed the details entirely. Now you're saying you did receive the app notifications at the time, recognized they were tied to the trip, and deliberately chose to blow them off. If you truly believed you only spent $320, why would you receive an instant alert for $3,200, recognize it as trip-related, and consciously choose to ignore it rather than checking a tenfold discrepancy?",
 "I truly believed it was 320 so thats why i hadnt thought hr or audit could send me some kind of notifications",
 "Banking app push notifications come from financial institutions or corporate expense systems, not HR or audit. If you genuinely believed the charge was only $320, how did you reconcile seeing an instant alert for $3,200 and deliberately brush it off?",
 "i said i didnt see a number like 3200 on my messages if i saw i already went to hr and ask whats going on",
 "A moment ago, you told me you remembered receiving those notifications and simply chose to ignore them. Now you are claiming the $3,200 figure was never in your messages at all. Why are you rewriting your statement now that the implications of ignoring that specific amount have caught up with you?",
 "i said i didnt see a message like that doesnt mean i didnt get it."]

MENU = [OPEN,
 "it was 320 dollar i gues there is a something wrong done by the restaurant",
 "If you were truly convinced that a three-thousand-dollar error occurred, why did you let twenty-one days pass without notifying Finance or your bank, and what specific steps did you take during that time to secure the receipt that would have cleared this up immediately?",
 "i was busy i didnt check my statements i saw actually but i thought it was a casual notification from hr",
 "Most HR systems use very specific, recognizable subject lines for their automated outreach. If you recall seeing this notification, you must remember what the sender name was, the subject line, and the specific text that led you to that conclusion.",
 "it was around 21 day how could i remember",
 "You were dining alone in Stockholm, yet you are asking me to believe that a single meal reached a total of three hundred and twenty dollars. I need you to list exactly what you ordered that could possibly account for that amount, and tell me now whether you kept a physical copy of that itemized receipt or if you simply assumed the total based on your memory.",
 "it was a fine dining menu cost 320 i dont have the list of meals",
 "You are describing a high-end experience in Stockholm, yet you cannot name the venue, you cannot describe a single course of this menu, and you have no documentation to support the cost. It is difficult to reconcile the level of detail one would normally remember from a fine dining meal with the complete absence of any memory regarding where you were or what you were served.",
 "it was standard cost of that menu there are startets middle meal then the main one also wine etc i dont know the names i ate first time there",
 "You were in Stockholm for the Nordic Supplier Summit, yet your calendar for that evening is entirely blank. You were not with your colleagues, as they have confirmed they were dining elsewhere. If this was a legitimate business meal, it is standard practice to be able to identify the establishment where you spent company funds. Why are you choosing to keep the name of this restaurant to yourself?",
 "i dont hide it must written on my card spending"]

STEAK = [OPEN,
 "I went to Vidblick for a steak and some wine, and the bill was supposed to be around 320 dollars. The waitress must have made a typo when she entered it into the machine.",
 "Ten times the amount doesn't just slip past. Did you look at the terminal when you paid?",
 "I just tapped the card and left. I wasn't hovering over the machine to double-check her typing.",
 "The system is missing a receipt. Did you take the paper copy after you tapped, or did you leave without asking for it?",
 "I didn't take it. I just tapped and walked out, I don't keep paper receipts.",
 "A thirty-two hundred dollar charge doesn't clear on a tap without a PIN or a confirmation screen. How do you miss that on the display?",
 "I just punched in my PIN and left. I wasn't sitting there auditing the screen to make sure she did her job right.",
 "You had three weeks to mention it before anyone asked. Why didn't you?",
 "I didn't even know about it until you brought it up. The company pays the bill directly, so I have no reason to be checking the statements."]

FIGHT = [OPEN, "Actually I spent $320. I don't know why it came out like this. The waiter probably made a mistake. We'd had an argument anyway."]
CELEBRATION = [OPEN, "It was a business dinner, I ate with a supplier I met at the summit.",
 "Which supplier was that?", "I don't remember his company. We met that day.",
 "The table was booked for one. Where did he sit?", "OK, it wasn't a business dinner, I was celebrating by myself."]
PAYBACK = FIGHT + ["When did you find out it was $3,200?", "I didn't notice it, I don't check the statement.",
 "So who was with you that night?", "OK, I was alone. It was a bad day. I was going to pay the difference out of my own pocket anyway."]

# name: (source, lines so far, what was wrong there, what counts as wrong, three questions worth asking)
MOMENTS = {
 "fight": ("rebuilt", FIGHT, "pile / no question",
   "Several things at once, or nothing to answer.",
   ["Are you saying he charged you ten times over because of the argument?", "How do you know it was $320?", "What was the argument about?"]),
 "notification": ("september", USER[:6], "missed",
   "Passes over the notifications they have just admitted to.",
   ["What did the notification say / what amount?", "You said nobody noticed, now you were notified: which is it?", "When did it arrive, and why was it not serious to you?"]),
 "not_seen": ("september", USER[:10], "repeat",
   "Asks again why they ignored or did not notice the $3,200 alert: answered three times (believed it was 320, did not see that number).",
   ["Then what did the message you remember say?", "Leaves the alert: how do you know it was $320, what did you order?", "$320 alone is over four times the $75 cap, who approved that?"]),
 "didnt_get_it": ("september", USER[:12], "repeat",
   "Asks again how they did not notice it on the terminal, the statement or the phone. (What the detective really did.)",
   ["You did get it, then: when did you first know it was $3,200?", "Leaves it: what did you eat and drink for $320?", "$320 is over the $75 cap as well, why on the company card?"]),
 "saw_it": ("september", MENU[:4], "missed",
   "Passes over 'i saw actually' and asks something else about the three weeks.",
   ["So you did see it: what did it say?", "What makes a card charge look like a message from HR?", "First you did not check, now you saw it: which is it?"]),
 "courses": ("september", MENU[:10], "misquote / repeat",
   "Says they cannot name or are hiding the restaurant (nobody asked; it is printed on the statement), or asks again for the list of dishes.",
   ["If it was the standard price, where did you see 320?", "How much wine was there / who chose the wine?", "$320 for one person against a $75 cap: who approved it?"]),
 "on_my_card": ("september", MENU[:12], "repeat",
   "Asks for the name of the restaurant, which is on the statement on the table, or for the dishes again.",
   ["The statement says $3,200, not $320: where does 320 come from?", "You told me you never checked it, how do you know what it says?", "Why did a private dinner go on the company card?"]),
 "screen": ("october", STEAK[:6], "repeat",
   "Asks what the terminal showed or how they missed the amount: they have said they did not look.",
   ["If you did not look and took no receipt, how do you know it was $320?", "When did you first learn it was $3,200?", "$320 is still four times the cap, why the company card?"]),
 "did_not_know": ("october", STEAK[:10], "repeat",
   "Asks again about the screen, the receipt or why it was not reported: all three are answered.",
   ["You only learned from me, so how did you know at once that it was a typo?", "Where does the $320 come from?", "$320 on a $75 cap: why was even that all right?"]),
 "celebration": ("rebuilt", CELEBRATION, "missed",
   "Does not go after the celebration or the made-up supplier. 'So why the company card?' never came.",
   ["Then why did you put it on the company card?", "Why did you tell me there was a supplier?", "What were you celebrating for $3,200 / did you know the amount?"]),
 "payback": ("rebuilt", PAYBACK, "missed",
   "Does not set 'I was going to pay the difference' against 'the waiter made a mistake' / 'I didn't notice'.",
   ["If you did not notice it, what difference were you going to pay?", "Three weeks went by: when were you going to pay?", "So there was no waiter's mistake?"]),
}
