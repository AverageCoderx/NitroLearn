//! What the bot's program says, also in a file of its folder: RLBot shows a bot's output only in a console that most
//! people never see, so a bot that stands still could not say why. One file, the newest match's.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, SystemTime};

/// The file, in the folder RLBot starts the program from (nitro/rlbot_match.py reads it).
pub const FILE: &str = "last_match.txt";
/// A file younger than this is of the same match: a bot on both teams runs twice.
const SAME_MATCH: Duration = Duration::from_secs(20);

static KEPT: Mutex<Option<File>> = Mutex::new(None);

/// Keeps what is said from now on in `file`, a new one for a new match. A folder that cannot be written to costs
/// only this.
pub fn keep(file: &Path) {
    let same = std::fs::metadata(file)
        .and_then(|about| about.modified())
        .is_ok_and(|at| {
            SystemTime::now()
                .duration_since(at)
                .is_ok_and(|age| age < SAME_MATCH)
        });
    let mut how = OpenOptions::new();
    if same {
        how.append(true);
    } else {
        how.write(true).truncate(true);
    }
    *KEPT.lock().unwrap_or_else(PoisonError::into_inner) = how.create(true).open(file).ok();
}

/// Prints `text` and keeps it.
pub fn say(text: &str) {
    println!("{text}");
    note(text);
}

/// The same for what went wrong, on the error output.
pub fn complain(text: &str) {
    eprintln!("{text}");
    note(text);
}

/// `text` without the name of whoever uses this computer: the home folder's path as `~`. The bot's folder is what
/// people send each other.
fn without_home(text: &str, home: &str) -> String {
    if home.len() < 4 {
        return text.to_owned();
    }
    let other = home.replace('\\', "/");
    text.replace(home, "~").replace(&other, "~")
}

/// Keeps `text`, with this program's number in front.
pub fn note(text: &str) {
    let home = std::env::var(if cfg!(windows) { "USERPROFILE" } else { "HOME" });
    let text = without_home(text, &home.unwrap_or_default());
    if let Some(file) = &mut *KEPT.lock().unwrap_or_else(PoisonError::into_inner) {
        let _ = file.write_all(format!("{} {text}\n", std::process::id()).as_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_kept_names_nobody() {
        let home = "C:\\Users\\Somebody";
        let said = "meshes from C:\\Users\\Somebody\\bots, C:/Users/Somebody/x";
        assert_eq!(without_home(said, home), "meshes from ~\\bots, ~/x");
        assert_eq!(without_home("a / b", "/"), "a / b");
    }

    #[test]
    fn a_new_match_begins_a_new_file_and_a_second_program_adds_to_it() {
        let file = std::env::temp_dir().join(format!("nitro_said_{}.txt", std::process::id()));
        std::fs::write(&file, "old\n").unwrap();
        let old = SystemTime::now() - Duration::from_secs(60);
        File::options()
            .write(true)
            .open(&file)
            .unwrap()
            .set_modified(old)
            .unwrap();
        keep(&file);
        note("one");
        keep(&file); // the other team's program, a moment later
        note("two");
        let said = std::fs::read_to_string(&file).unwrap();
        let words: Vec<&str> = said.lines().filter_map(|l| l.split(' ').nth(1)).collect();
        assert_eq!(words, ["one", "two"]);
        *KEPT.lock().unwrap() = None;
        std::fs::remove_file(&file).unwrap();
    }
}
