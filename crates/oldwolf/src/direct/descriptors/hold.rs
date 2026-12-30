//! What a slot shows until its new picture is on the card (`SLOTS_HOLD`).
//!
//! A descriptor written now is read by everything the card has yet to run, and
//! it is a frame or two behind. A view that got its image was put into its slots
//! at once, and the first copy into that image went into the next command
//! buffer: the frames in between sampled what lay in that piece of memory
//! before, mostly another texture. A roof had the picture of something else for
//! one frame, some frames after the camera had turned.
//!
//! So a view shows its image when the batch with its first copy is done. Until
//! then its slots show what they showed. The title keeps a slot for a texture:
//! of 2,900 descriptors that took the place of another one (core2-160) 95 in a
//! hundred had its size and format, and named the same picture with other levels
//! or at another address. So the image of the descriptor of before stands in, or
//! else the small levels of the new one.

use super::*;

pub(in crate::direct) fn on() -> bool {
    crate::live::on(crate::live::Id::SlotsHold)
}

/// Since the start: views that waited for a copy, images of before that stood
/// in, descriptors that had none to stand in, views shown after a wait, the
/// frames those waited, given up, and the longest wait since the last report.
pub(in crate::direct) static WORK: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

fn add(what: usize, n: u64) {
    WORK[what].fetch_add(n, Ordering::Relaxed);
}

/// Frames an image stands in at most. Its memory is wanted for others.
const FRAMES: u64 = 60;

/// Who waits or is stood in for.
static HELD: Mutex<Vec<Weak<View>>> = Mutex::new(Vec::new());

pub(in crate::direct) fn held() -> usize {
    HELD.lock().unwrap_or_else(|e| e.into_inner()).len()
}

/// Views that stood in, for the batch behind the last that may use them.
static LEFT: Mutex<Vec<Arc<OwnedImageView>>> = Mutex::new(Vec::new());

pub(in crate::direct) fn take_left() -> Vec<Arc<OwnedImageView>> {
    std::mem::take(&mut *LEFT.lock().unwrap_or_else(|e| e.into_inner()))
}

/// `view` is in no slot any more.
pub(in crate::direct) fn leave(view: Arc<OwnedImageView>) {
    LEFT.lock().unwrap_or_else(|e| e.into_inner()).push(view);
}

/// Textures whose copy waits until they stand in for nobody.
static PUT_OFF: Mutex<Vec<Arc<Texture>>> = Mutex::new(Vec::new());

/// Puts the copy into `texture` off.
pub(in crate::direct) fn put_off(texture: &Arc<Texture>) {
    if texture.put_off() {
        PUT_OFF.lock().unwrap_or_else(|e| e.into_inner()).push(texture.clone());
    }
}

/// Those of `owner` whose copy can be made now.
pub(in crate::direct) fn take_thawed(owner: &Device) -> Vec<Arc<Texture>> {
    let mut list = PUT_OFF.lock().unwrap_or_else(|e| e.into_inner());
    list.extract_if(.., |texture| std::ptr::eq(&*texture.resource.device, owner) && texture.was_put_off()).collect()
}

/// The image of another descriptor. Its texture gets no new bytes meanwhile:
/// its memory may have another picture by now.
struct StandIn {
    view: Arc<OwnedImageView>,
    of: Option<Arc<Texture>>,
    thaws: u32,
}

impl StandIn {
    fn new(view: Arc<OwnedImageView>, of: Option<Arc<Texture>>) -> Self {
        let thaws = of.as_ref().map_or(0, |of| of.thaws());
        if let Some(of) = &of {
            of.freeze();
        }
        Self { view, of, thaws }
    }

    /// Its texture got a picture of its own again, into the same image.
    fn is_another(&self) -> bool {
        self.of.as_ref().is_some_and(|of| of.thaws() != self.thaws)
    }
}

impl Drop for StandIn {
    fn drop(&mut self) {
        if let Some(of) = &self.of {
            of.unfreeze();
        }
    }
}

#[derive(Default)]
pub(super) struct Hold {
    stand_in: Option<StandIn>,
    since: u64,
}

impl Hold {
    fn over(&mut self) {
        if let Some(stand_in) = self.stand_in.take() {
            LEFT.lock().unwrap_or_else(|e| e.into_inner()).push(stand_in.view.clone());
        }
    }
}

fn frame() -> u64 {
    crate::copy_backing::frame_number()
}

impl View {
    pub(super) fn holding(&self) -> std::sync::MutexGuard<'_, Hold> {
        self.hold.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Its image is there, and the first copy into it is not through yet.
    pub(in crate::direct) fn waits(&self) -> bool {
        self.waits_for.load(Ordering::Acquire) != 0
    }

    /// It shows the image of another one.
    pub(in crate::direct) fn is_stood_in(&self) -> bool {
        self.stand_in.load(Ordering::Acquire) != 0
    }

    #[cfg(test)]
    pub(in crate::direct) fn shows_nothing(&self) -> bool {
        self.handle() == self.placeholder
    }

    /// `done` copies of its texture are through: whether it waited for that.
    pub(in crate::direct) fn waited_for(&self, done: u64) -> bool {
        let waits = self.waits_for.load(Ordering::SeqCst);
        waits != 0 && waits <= done
    }

    /// `created` is its image from now on. It is shown once `wait` copies of the
    /// texture are through. What nobody has any more is returned, or the view
    /// of the same image that somebody else made first.
    pub(super) fn install(
        &self,
        created: Arc<OwnedImageView>,
        wait: Option<u64>,
    ) -> std::result::Result<Option<Arc<OwnedImageView>>, vk::ImageView> {
        let mut hold = self.holding();
        let handle = created.handle.as_raw();
        let mut old = {
            let mut resident = self.resident.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(first) = resident.as_ref().filter(|first| Arc::ptr_eq(&first.image, &created.image)) {
                return Err(first.handle);
            }
            resident.replace(created)
        };
        let Some(wait) = wait else {
            self.show(&mut hold, handle);
            return Ok(old);
        };
        let now = self.current.load(Ordering::Acquire);
        if hold.stand_in.is_none() {
            hold.since = frame();
        }
        if let Some(shown) = old.take_if(|old| old.handle.as_raw() == now) {
            hold.over();
            hold.stand_in = Some(StandIn::new(shown, None));
            self.stand_in.store(now, Ordering::Release);
        }
        self.waits_for.store(wait, Ordering::SeqCst);
        add(0, 1);
        Ok(old)
    }

    fn show(&self, hold: &mut Hold, handle: u64) {
        self.current.store(handle, Ordering::Release);
        self.waits_for.store(0, Ordering::SeqCst);
        self.stand_in.store(0, Ordering::Release);
        hold.over();
    }

    /// Shows its image if it does not yet. The slots are for the caller.
    pub(in crate::direct) fn show_image(&self) -> bool {
        let mut hold = self.holding();
        if !self.waits() && self.stand_in.load(Ordering::Acquire) == 0 {
            return false;
        }
        let image = self.resident.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|view| view.handle.as_raw());
        let Some(image) = image else { return false };
        let waited = frame().saturating_sub(hold.since);
        add(3, 1);
        add(4, waited);
        WORK[6].fetch_max(waited, Ordering::Relaxed);
        self.show(&mut hold, image);
        true
    }

    /// Nothing stands in for it any more, whatever it has.
    fn give_up(&self) {
        if self.show_image() {
            return;
        }
        let mut hold = self.holding();
        let standing = self.filled_tail().unwrap_or(self.placeholder);
        self.show(&mut hold, standing.as_raw());
    }

    /// What stays when its image goes.
    pub(super) fn standing(&self) -> vk::ImageView {
        match self.stand_in.load(Ordering::Acquire) {
            0 => self.filled_tail().unwrap_or(self.placeholder),
            handle => vk::ImageView::from_raw(handle),
        }
    }

    /// Installs a newly GPU-finished mip-handle image view on this `View`,
    /// releasing any `stand_in` to `LEFT` and returning the previous resident
    /// `OwnedImageView` for safe retirement behind the GPU.
    pub(in crate::direct) fn install_mip_view(
        &self,
        created: Arc<OwnedImageView>,
    ) -> Option<Arc<OwnedImageView>> {
        let mut hold = self.holding();
        let handle = created.handle.as_raw();
        let old = self
            .resident
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .replace(created);
        self.show(&mut hold, handle);
        old
    }

    pub(super) fn stand_in_image(&self) -> Option<Arc<Image>> {
        self.holding()
            .stand_in
            .as_ref()
            .map(|stand_in| stand_in.view.image.clone())
    }

    /// What it shows now, if that is a GPU-ready picture suitable as a stand-in
    /// for a mip-handle view waiting for its GPU upload/copy batch to retire.
    fn shown_for_mip(&self) -> Option<StandIn> {
        let hold = self.holding();
        if let Some(stand_in) = &hold.stand_in {
            if stand_in.is_another() {
                return None;
            }
            return Some(StandIn::new(stand_in.view.clone(), stand_in.of.clone()));
        }
        if self.waits() {
            return None;
        }
        let view = self.resident.lock().unwrap_or_else(|e| e.into_inner()).clone()?;
        if view.handle != self.handle() {
            return None;
        }
        if self.mip_handle.is_some() {
            return Some(StandIn::new(view, None));
        }
        let texture = self.placed.as_ref().filter(|texture| texture.is_through())?;
        Some(StandIn::new(view, Some(texture.clone())))
    }

    /// Whether `other` (a mip-handle view) can safely display `self`'s image as
    /// a stand-in until its GPU upload/copy retires.
    fn is_like_mip(&self, other: &View) -> bool {
        !self.writable
            && !other.writable
            && self.depth_storage.is_none()
            && other.depth_storage.is_none()
            && (self.spec.format, self.spec.kind) == (other.spec.format, other.spec.kind)
            && self.spec.range.layer_count == other.spec.range.layer_count
    }

    /// What it shows now, if that is a picture the card has.
    fn shown(&self, to: &Texture) -> Option<StandIn> {
        let hold = self.holding();
        let other = |of: &Arc<Texture>| (!std::ptr::eq(&**of, to)).then(|| of.clone());
        if let Some(stand_in) = &hold.stand_in {
            if stand_in.is_another() {
                return None;
            }
            return Some(StandIn::new(stand_in.view.clone(), stand_in.of.as_ref().and_then(other)));
        }
        if self.waits() {
            return None;
        }
        let texture = self.placed.as_ref().filter(|texture| texture.is_through())?;
        let view = self.resident.lock().unwrap_or_else(|e| e.into_inner()).clone()?;
        (view.handle == self.handle()).then(|| StandIn::new(view, other(texture)))
    }

    /// Whether the title may well mean the same picture.
    fn is_like(&self, other: &View) -> bool {
        let (a, b) = (&self.resource.desc, &other.resource.desc);
        !self.writable
            && !other.writable
            && self.depth_storage.is_none()
            && other.depth_storage.is_none()
            && (a.width, a.height, a.depth_or_array_size, a.format, a.dimension)
                == (b.width, b.height, b.depth_or_array_size, b.format, b.dimension)
            && (self.spec.format, self.spec.kind) == (other.spec.format, other.spec.kind)
            && self.spec.range.layer_count == other.spec.range.layer_count
    }
}

/// `is` takes the place of `was` in a slot.
pub(super) fn take_over(was: &Arc<View>, is: &Arc<View>) {
    if Arc::ptr_eq(was, is) {
        return;
    }
    // Event-driven mip-handle views ALWAYS enforce Mandy's `hold` invariant so
    // a slot never switches to black before the new texture's GPU copy retires,
    // regardless of `SLOTS_HOLD`.
    if is.mip_handle.is_some() {
        if is.is_resident() || !was.is_like_mip(is) {
            return;
        }
        let Some(stand_in) = was.shown_for_mip() else {
            return;
        };
        let mut hold = is.holding();
        if hold.stand_in.is_some() || is.is_resident() {
            return;
        }
        let handle = stand_in.view.handle.as_raw();
        hold.since = frame();
        hold.stand_in = Some(stand_in);
        is.stand_in.store(handle, Ordering::Release);
        is.current.store(handle, Ordering::Release);
        drop(hold);
        super::super::mip_events::note_held_view();
        HELD.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(is));
        return;
    }
    if !on() || !was.is_like(is) {
        return;
    }
    let Some(texture) = is.placed.as_ref().filter(|texture| texture.by_copy()) else { return };
    // Its memory has the picture the title wants from now on.
    texture.thaw();
    if is.is_resident() && texture.waits_for_copy().is_none() {
        return;
    }
    let Some(stand_in) = was.shown(texture) else {
        add(2, 1);
        return;
    };
    let mut hold = is.holding();
    if hold.stand_in.is_some() {
        return;
    }
    let there = is.resident.lock().unwrap_or_else(|e| e.into_inner()).is_some();
    let wait = if there { texture.waits_for_copy() } else { None };
    if there && wait.is_none() {
        return;
    }
    let handle = stand_in.view.handle.as_raw();
    if !is.waits() {
        hold.since = frame();
    }
    hold.stand_in = Some(stand_in);
    is.stand_in.store(handle, Ordering::Release);
    if let Some(wait) = wait {
        is.waits_for.store(wait, Ordering::SeqCst);
    }
    is.current.store(handle, Ordering::Release);
    drop(hold);
    add(1, 1);
    if wait.is_some() {
        wait_for(texture, is);
    } else {
        HELD.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(is));
    }
}

/// `view` hears when the copies it waits for are through. True if they are, and
/// it shows its image already.
pub(in crate::direct) fn wait_for(texture: &Texture, view: &Arc<View>) -> bool {
    HELD.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(view));
    texture.tell(view) && view.show_image()
}

/// Those of `owner` that have waited too long, or whose copy came by another
/// way: their slots are to be written.
pub(in crate::direct) fn sweep(owner: &Device) -> Vec<Arc<View>> {
    let now = frame();
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    HELD.lock().unwrap_or_else(|e| e.into_inner()).retain(|view| {
        let Some(view) = view.upgrade() else { return false };
        if !view.waits() && view.stand_in.load(Ordering::Acquire) == 0 || !seen.insert(Arc::as_ptr(&view).addr()) {
            return false;
        }
        let late = {
            let hold = view.holding();
            now.saturating_sub(hold.since) > FRAMES || hold.stand_in.as_ref().is_some_and(StandIn::is_another)
        };
        let there = view.waits()
            && view.mip_handle.is_none()
            && view.placed.as_ref().is_none_or(|texture| texture.waits_for_copy().is_none());
        if !late && !there || !std::ptr::eq(&*view.resource.device, owner) {
            return true;
        }
        out.push((view, late && !there));
        false
    });
    out.into_iter()
        .map(|(view, late)| {
            if late {
                add(5, 1);
                view.give_up();
            } else {
                view.show_image();
            }
            view
        })
        .collect()
}
